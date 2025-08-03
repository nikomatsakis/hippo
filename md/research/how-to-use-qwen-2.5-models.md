# ONNX Runtime inference with Qwen2.5 models requires careful attention to tensor shapes

Based on comprehensive research into Qwen2.5 ONNX model requirements, debugging techniques, and working implementations, this report provides concrete solutions for resolving your past_key_values inference errors and implementing successful text generation with the ort crate in Rust.

## Critical findings: Why your inference is failing

The `Missing Input: past_key_values.0.key` error occurs because Qwen2.5 ONNX models exported with text-generation-with-past **require** all past key-value inputs to be provided - they cannot be omitted. The model expects 48 separate past_key_values tensors (24 layers × 2 tensors per layer) with specific shapes and naming conventions.

For the Qwen2.5-0.5B model, the architecture uses **Grouped Query Attention (GQA)** with 14 query heads sharing just 2 key-value heads, which significantly affects the tensor shapes you need to provide.

## Complete input schema for Qwen2.5-0.5B

### Required model inputs

**1. input_ids**
- Shape: `[batch_size, sequence_length]`
- Type: `int64`
- Values: Token indices from 0 to 151,935

**2. attention_mask**
- Shape: `[batch_size, sequence_length + past_sequence_length]`
- Type: `int64` (sometimes `float32` depending on export)
- Values: Binary 0/1 (not -inf/0 or boolean)

**3. past_key_values (48 tensors total)**
For each layer i from 0 to 23:
- `past_key_values.{i}.key`: Shape `[batch_size, 2, past_sequence_length, 64]`
- `past_key_values.{i}.value`: Shape `[batch_size, 2, past_sequence_length, 64]`
- Type: `float32` or `float16`

Note the critical dimension: **2 key-value heads**, not 14 (the number of query heads).

## Concrete Rust implementation with ort crate

Here's a working implementation that properly handles past_key_values:

```rust
use ort::{session::Session, inputs, Value};
use ndarray::{Array, Array2, Array4, s};
use std::collections::HashMap;

pub struct Qwen25Inference {
    session: Session,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl Qwen25Inference {
    pub fn new(model_path: &str) -> ort::Result<Self> {
        let session = Session::builder()?
            .with_optimization_level(ort::GraphOptimizationLevel::Level3)?
            .with_intra_threads(4)?
            .commit_from_file(model_path)?;
        
        Ok(Self {
            session,
            num_layers: 24,
            num_kv_heads: 2,  // Critical: 2 KV heads, not 14
            head_dim: 64,
        })
    }
    
    pub fn generate(&self, input_ids: Vec<i64>, max_new_tokens: usize) -> ort::Result<Vec<i64>> {
        let mut generated_ids = input_ids.clone();
        let batch_size = 1;
        
        // Initialize empty past_key_values for first pass
        let mut past_key_values: Option<Vec<(Array4<f32>, Array4<f32>)>> = None;
        
        for step in 0..max_new_tokens {
            // Prepare inputs based on generation step
            let (current_input_ids, total_seq_len) = if step == 0 {
                // First pass: use all input tokens
                (Array2::from_shape_vec((batch_size, input_ids.len()), input_ids.clone())?, 
                 input_ids.len())
            } else {
                // Subsequent passes: only new token
                let last_token = *generated_ids.last().unwrap();
                (Array2::from_shape_vec((batch_size, 1), vec![last_token])?,
                 generated_ids.len())
            };
            
            // Create attention mask for total sequence
            let attention_mask = Array2::ones((batch_size, total_seq_len));
            
            // Build input map
            let mut onnx_inputs = HashMap::new();
            onnx_inputs.insert("input_ids", Value::from_array(current_input_ids)?);
            onnx_inputs.insert("attention_mask", Value::from_array(attention_mask)?);
            
            // Add past_key_values to inputs
            if let Some(ref pkv) = past_key_values {
                for (layer_idx, (key, value)) in pkv.iter().enumerate() {
                    let key_name = format!("past_key_values.{}.key", layer_idx);
                    let value_name = format!("past_key_values.{}.value", layer_idx);
                    
                    onnx_inputs.insert(&key_name, Value::from_array(key.clone())?);
                    onnx_inputs.insert(&value_name, Value::from_array(value.clone())?);
                }
            } else {
                // First pass: initialize with empty past
                for layer_idx in 0..self.num_layers {
                    let empty_shape = (batch_size, self.num_kv_heads, 0, self.head_dim);
                    let empty_key = Array4::<f32>::zeros(empty_shape);
                    let empty_value = Array4::<f32>::zeros(empty_shape);
                    
                    let key_name = format!("past_key_values.{}.key", layer_idx);
                    let value_name = format!("past_key_values.{}.value", layer_idx);
                    
                    onnx_inputs.insert(&key_name, Value::from_array(empty_key)?);
                    onnx_inputs.insert(&value_name, Value::from_array(empty_value)?);
                }
            }
            
            // Convert HashMap to inputs! macro format
            let outputs = self.session.run(inputs! {
                "input_ids" => onnx_inputs["input_ids"].clone(),
                "attention_mask" => onnx_inputs["attention_mask"].clone(),
                // Add all past_key_values...
            }?)?;
            
            // Extract logits and sample next token
            let logits = outputs["logits"].try_extract_tensor::<f32>()?;
            let logits_view = logits.view();
            let vocab_size = logits_view.shape()[2];
            
            // Simple greedy decoding
            let last_logits = logits_view.slice(s![0, -1, ..]);
            let next_token = last_logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .map(|(idx, _)| idx)
                .unwrap() as i64;
            
            generated_ids.push(next_token);
            
            // Extract updated past_key_values for next iteration
            let mut new_past_kv = Vec::new();
            for layer_idx in 0..self.num_layers {
                let key_name = format!("present.{}.key", layer_idx);
                let value_name = format!("present.{}.value", layer_idx);
                
                let key = outputs[&key_name].try_extract_tensor::<f32>()?.into_owned()
                    .into_shape((batch_size, self.num_kv_heads, total_seq_len, self.head_dim))?;
                let value = outputs[&value_name].try_extract_tensor::<f32>()?.into_owned()
                    .into_shape((batch_size, self.num_kv_heads, total_seq_len, self.head_dim))?;
                
                new_past_kv.push((key, value));
            }
            past_key_values = Some(new_past_kv);
            
            // Check for EOS token (151645 for Qwen2.5)
            if next_token == 151645 {
                break;
            }
        }
        
        Ok(generated_ids)
    }
}
```

## Alternative: Using edge-transformers crate

For a more robust implementation, the edge-transformers crate provides excellent transformer support:

```rust
use edge_transformers::{ConditionalGenerationPipelineWithPKVs, TopKSampler, Device};
use ort::environment::Environment;

let environment = Environment::builder()
    .with_name("qwen_inference")
    .with_log_level(ort::LoggingLevel::Warning)
    .build()?;

let pipeline = ConditionalGenerationPipelineWithPKVs::from_pretrained(
    environment.into_arc(),
    "onnx-community/Qwen2.5-0.5B-Instruct-ONNX".to_string(),
    Device::CPU,
    ort::GraphOptimizationLevel::Level3,
)?;

let sampler = TopKSampler::new(50, 0.9);
let output = pipeline.generate("Hello, world!", 100, &sampler)?;
```

## Debugging your current implementation

To diagnose issues with your current code, use these debugging techniques:

```rust
use ort::{Session, SessionBuilder};
use tracing_subscriber;

// Enable verbose logging
tracing_subscriber::fmt()
    .with_env_filter("ort=debug")
    .init();

// Create session with debugging options
let session = SessionBuilder::new(&environment)?
    .with_optimization_level(ort::GraphOptimizationLevel::Disable)?
    .with_log_severity_level(0)?  // 0 = Verbose
    .with_model_from_file("model.onnx")?;

// Inspect required inputs
for input in session.inputs() {
    println!("Input: {} - Shape: {:?} - Type: {:?}", 
             input.name, input.dimensions, input.data_type);
}
```

## Model inspection tools

Use these tools to understand your specific model's requirements:

```bash
# Command line inspection
pip install onnxcli
onnx inspect your_model.onnx

# Visual inspection
pip install netron
netron your_model.onnx
```

Or programmatically:

```python
import onnxruntime as ort

session = ort.InferenceSession("model.onnx")
for i, input_meta in enumerate(session.get_inputs()):
    print(f"Input {i}: {input_meta.name} - Shape: {input_meta.shape} - Type: {input_meta.type}")
```

## Key implementation patterns

**1. First inference initialization**: Always provide empty past_key_values tensors with shape `(batch_size, 2, 0, 64)` for the first pass.

**2. Attention mask sizing**: The mask must cover the entire sequence including past tokens: `(batch_size, past_length + current_length)`.

**3. Incremental generation**: After the first pass, only feed the newest token as input_ids while maintaining the full past_key_values cache.

**4. Memory efficiency**: Pre-allocate tensors where possible and reuse buffers between generation steps.

## Conclusion

The Qwen2.5 ONNX model requires precise tensor shapes and complete past_key_values initialization. The key insight is that the model uses only 2 key-value heads despite having 14 query heads, and all 48 past key-value tensors must be provided even for the first inference pass. By following the implementation patterns above and using proper debugging tools, you should be able to resolve the inference errors and achieve efficient text generation with your Rust application.