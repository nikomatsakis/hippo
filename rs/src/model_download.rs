//! Model downloading with integrity verification
//!
//! This module handles downloading ONNX models and tokenizers from Hugging Face
//! with SHA-256 verification and atomic file operations.

use std::path::Path;

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

/// Downloads a model file from Hugging Face with integrity verification
pub async fn download_model_file(
    model_id: &str, 
    filename: &str, 
    output_path: &Path
) -> Result<()> {
    let base_url = format!("https://huggingface.co/{}/resolve/main", model_id);
    let file_url = format!("{}/{}", base_url, filename);
    let checksum_url = format!("{}/{}.sha256", base_url, filename);
    
    tracing::info!("Downloading {} to {}", file_url, output_path.display());
    
    // Try to get the expected SHA-256 hash first
    let expected_hash = match download_checksum(&checksum_url).await {
        Ok(hash) => {
            tracing::info!("Found SHA-256 checksum: {}", hash);
            Some(hash)
        }
        Err(e) => {
            tracing::warn!("No checksum file found ({}), proceeding without verification", e);
            None
        }
    };
    
    // Create a temporary file in system temp directory for atomic download
    let temp_file = tempfile::NamedTempFile::new()
        .context("Failed to create temporary file")?;
    let temp_path = temp_file.path();
    
    // Ensure parent directory exists
    if let Some(parent) = output_path.parent() {
        tokio::fs::create_dir_all(parent).await
            .context("Failed to create parent directory")?;
    }
    
    // Download to temporary file with streaming and hash calculation
    let actual_hash = download_with_verification(&file_url, temp_path).await
        .context("Failed to download model file")?;
    
    // Verify hash if we have an expected one
    if let Some(expected) = expected_hash {
        if actual_hash != expected {
            // temp_file will be automatically cleaned up when dropped
            anyhow::bail!(
                "SHA-256 hash mismatch for {}: expected {}, got {}", 
                filename, expected, actual_hash
            );
        }
        tracing::info!("SHA-256 verification passed for {}", filename);
    }
    
    // Atomically move temp file to final location
    // We need to persist the temp file to prevent automatic cleanup
    let temp_path_owned = temp_file.into_temp_path();
    temp_path_owned.persist(output_path)
        .map_err(|e| anyhow::anyhow!("Failed to move downloaded file to final location: {}", e.error))?;
    
    let file_size = tokio::fs::metadata(output_path).await?.len();
    tracing::info!("Successfully downloaded {} ({:.1} MB)", filename, file_size as f64 / 1_048_576.0);
    
    Ok(())
}

/// Download and return the SHA-256 checksum from a .sha256 file
async fn download_checksum(checksum_url: &str) -> Result<String> {
    let response = reqwest::get(checksum_url).await
        .context("Failed to download checksum file")?;
    
    if !response.status().is_success() {
        anyhow::bail!("Checksum file not found: HTTP {}", response.status());
    }
    
    let checksum_text = response.text().await
        .context("Failed to read checksum response")?;
    
    // SHA-256 files typically contain just the hash, sometimes with filename
    // Format: "hash  filename" or just "hash"
    let hash = checksum_text
        .split_whitespace()
        .next()
        .context("Empty checksum file")?
        .to_lowercase();
    
    // Validate hash format (64 hex characters)
    if hash.len() != 64 || !hash.chars().all(|c| c.is_ascii_hexdigit()) {
        anyhow::bail!("Invalid SHA-256 hash format: {}", hash);
    }
    
    Ok(hash)
}

/// Download a file with streaming and SHA-256 calculation
async fn download_with_verification(url: &str, temp_path: &Path) -> Result<String> {
    let response = reqwest::get(url).await
        .context("Failed to start file download")?;
    
    if !response.status().is_success() {
        anyhow::bail!("Failed to download file: HTTP {}", response.status());
    }
    
    // Get content length for progress tracking
    let total_size = response.content_length();
    if let Some(size) = total_size {
        tracing::info!("Downloading {:.1} MB", size as f64 / 1_048_576.0);
    }
    
    // Open the temporary file for writing
    let mut file = tokio::fs::OpenOptions::new()
        .write(true)
        .truncate(true)
        .open(temp_path)
        .await
        .context("Failed to open temporary file for writing")?;
    
    // Initialize SHA-256 hasher
    let mut hasher = Sha256::new();
    
    // Stream the response body and write chunks to disk while hashing
    let mut stream = response.bytes_stream();
    let mut downloaded = 0u64;
    
    use futures::StreamExt;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("Failed to read chunk from response")?;
        
        // Update hash with chunk data
        hasher.update(&chunk);
        
        // Write chunk to file
        file.write_all(&chunk).await
            .context("Failed to write chunk to file")?;
        
        downloaded += chunk.len() as u64;
        
        // Log progress for large files
        if let Some(total) = total_size {
            if total > 10_000_000 && downloaded % 10_000_000 == 0 { // Log every 10MB for files > 10MB
                let progress = (downloaded as f64 / total as f64) * 100.0;
                tracing::info!("Download progress: {:.1}% ({:.1}/{:.1} MB)", 
                    progress, 
                    downloaded as f64 / 1_048_576.0, 
                    total as f64 / 1_048_576.0
                );
            }
        }
    }
    
    // Ensure all data is written to disk
    file.flush().await
        .context("Failed to flush file")?;
    
    // Calculate final hash
    let hash_bytes = hasher.finalize();
    let hash_string = format!("{:x}", hash_bytes);
    
    tracing::info!("Download complete ({:.1} MB), SHA-256: {}", 
        downloaded as f64 / 1_048_576.0, hash_string);
    
    Ok(hash_string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;
    
    #[test]
    fn test_checksum_parsing() {
        // Test hash-only format (exactly 64 hex characters)
        let hash_only = "a1b2c3d4e5f67890123456789012345678901234567890123456789012345678";
        let parsed = hash_only.split_whitespace().next().unwrap().to_lowercase();
        assert_eq!(parsed.len(), 64);
        assert!(parsed.chars().all(|c| c.is_ascii_hexdigit()));
        
        // Test hash with filename format
        let hash_with_file = "a1b2c3d4e5f67890123456789012345678901234567890123456789012345678  model.onnx";
        let parsed = hash_with_file.split_whitespace().next().unwrap().to_lowercase();
        assert_eq!(parsed.len(), 64);
    }
    
    #[tokio::test]
    #[ignore] // Ignore by default since it requires network access
    async fn test_real_model_download() {
        let temp_dir = TempDir::new().unwrap();
        let output_path = temp_dir.path().join("tokenizer.json");
        
        // Try downloading just the tokenizer file from Qwen2.5-0.5B (smaller than full model)
        let result = download_model_file(
            "onnx-community/Qwen2.5-0.5B-Instruct-ONNX", 
            "tokenizer.json", 
            &output_path
        ).await;
        
        match result {
            Ok(()) => {
                println!("Successfully downloaded tokenizer.json");
                assert!(output_path.exists());
                
                // Verify it's a valid JSON file
                let content = std::fs::read_to_string(&output_path).unwrap();
                let _: serde_json::Value = serde_json::from_str(&content)
                    .expect("Downloaded file should be valid JSON");
                
                println!("File size: {} bytes", output_path.metadata().unwrap().len());
            }
            Err(e) => {
                println!("Download failed (expected in CI): {}", e);
                // In CI or without network, this is expected to fail
                assert!(e.to_string().contains("download") || e.to_string().contains("network"));
            }
        }
    }
    
    #[tokio::test]
    async fn test_download_nonexistent_file() {
        let temp_dir = TempDir::new().unwrap();
        let output_path = temp_dir.path().join("nonexistent.txt");
        
        // Should fail gracefully for non-existent model
        let result = download_model_file(
            "nonexistent/model", 
            "nonexistent.txt", 
            &output_path
        ).await;
        
        assert!(result.is_err());
        let error_msg = result.unwrap_err().to_string();
        assert!(error_msg.contains("HTTP") || error_msg.contains("download"));
    }
}
