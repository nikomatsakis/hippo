//! Integration tests for conversation tracking
//!
//! Tests the conversation tracking system with simulated conversations
//! and validates summary quality using embeddings.

use anyhow::Result;
use hippo::{conversation::ConversationTracker, search::SearchEngine};
use tempfile::TempDir;
use tokio;

/// Calculate cosine similarity between two embeddings
fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "Embeddings must have the same length");

    let dot_product: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        (dot_product / (norm_a * norm_b)) as f64
    }
}

/// Test conversation tracking with a simulated development workflow
#[tokio::test]
#[ignore] // Requires Ollama to be running
async fn test_development_workflow_conversation() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let storage_dir = temp_dir.path().to_path_buf();
    
    // Create conversation tracker
    let mut tracker = ConversationTracker::new(storage_dir).await?;
    
    // Simulate a development conversation
    let conversation = vec![
        "Hi again, Claude!",
        "I want to implement conversation tracking for the Hippo project",
        "Let's start by adding the ollama-rs dependency",
        "Now I need to create a ConversationTracker struct",
        "Can you help me implement the message processing hook?",
        "I think we should test this with integration tests first",
        "Let's create some mock LLM responses for testing",
    ];
    
    // Process each message
    for message in &conversation {
        tracker.process_user_message(message).await?;
        println!("After '{}': {}", message, tracker.get_current_summary());
    }
    
    let final_summary = tracker.get_current_summary();
    
    // Verify the summary captures key concepts
    assert!(final_summary.contains("implement") || final_summary.contains("development"));
    assert!(final_summary.contains("conversation") || final_summary.contains("tracking"));
    assert!(final_summary.contains("test") || final_summary.contains("testing"));
    
    // Verify message history is maintained
    assert_eq!(tracker.get_message_history().len(), 7);
    assert_eq!(tracker.get_message_history().back().unwrap(), "Let's create some mock LLM responses for testing");
    
    Ok(())
}

/// Test conversation tracking with a debugging workflow
#[tokio::test]
#[ignore] // Requires Ollama to be running
async fn test_debugging_workflow_conversation() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let storage_dir = temp_dir.path().to_path_buf();
    
    let mut tracker = ConversationTracker::new(storage_dir).await?;
    
    // Simulate a debugging conversation
    let conversation = vec![
        "I'm having trouble with the temporal scoring system",
        "The tests are failing with a serialization error",
        "Let me check the JSON output format",
        "I think the issue is with the current_importance field",
        "Can you help me debug this step by step?",
        "Let's run the tests again to see what happens",
    ];
    
    for message in &conversation {
        tracker.process_user_message(message).await?;
    }
    
    let final_summary = tracker.get_current_summary();
    
    // Verify debugging context is captured
    assert!(final_summary.contains("debug") || final_summary.contains("test"));
    assert!(final_summary.contains("temporal") || final_summary.contains("scoring"));
    assert!(final_summary.contains("error") || final_summary.contains("issue"));
    
    Ok(())
}

/// Test conversation tracking with a review workflow
#[tokio::test]
#[ignore] // Requires Ollama to be running
async fn test_review_workflow_conversation() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let storage_dir = temp_dir.path().to_path_buf();
    
    let mut tracker = ConversationTracker::new(storage_dir).await?;
    
    // Simulate a code review conversation
    let conversation = vec![
        "Let's review the conversation tracking implementation",
        "Can you check the ConversationTracker struct?",
        "I want to review the message processing logic",
        "How does the mock LLM compare to the real one?",
        "Let's examine the integration test coverage",
    ];
    
    for message in &conversation {
        tracker.process_user_message(message).await?;
    }
    
    let final_summary = tracker.get_current_summary();
    
    // Verify review context is captured
    assert!(final_summary.contains("review") || final_summary.contains("check"));
    assert!(final_summary.contains("conversation") || final_summary.contains("tracking"));
    
    Ok(())
}

/// Test conversation persistence across sessions
#[tokio::test]
#[ignore] // Requires Ollama to be running
async fn test_conversation_persistence() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let storage_dir = temp_dir.path().to_path_buf();
    
    // First session
    {
        let mut tracker = ConversationTracker::new(storage_dir.clone()).await?;
        tracker.process_user_message("I'm working on implementing conversation tracking").await?;
        tracker.process_user_message("This should persist across sessions").await?;
        
        assert_eq!(tracker.get_message_history().len(), 2);
    }
    
    // Second session (should load previous context)
    {
        let tracker = ConversationTracker::new(storage_dir).await?;
        
        // Should have loaded previous messages
        assert_eq!(tracker.get_message_history().len(), 2);
        assert!(tracker.get_current_summary().contains("implement") || tracker.get_current_summary().contains("conversation"));
    }
    
    Ok(())
}

/// Test summary quality using embeddings similarity
#[tokio::test]
#[ignore] // Requires Ollama and embedding model to be available
async fn test_summary_quality_with_embeddings() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let storage_dir = temp_dir.path().to_path_buf();
    
    let mut tracker = ConversationTracker::new(storage_dir).await?;
    let search_engine = SearchEngine::new();
    
    // Process a conversation about implementing features
    let conversation = vec![
        "I want to implement a new feature for user authentication",
        "Let's start by creating the login form",
        "Now I need to add password validation",
        "Can you help me implement JWT token generation?",
    ];
    
    for message in &conversation {
        tracker.process_user_message(message).await?;
    }
    
    let generated_summary = tracker.get_current_summary();
    let expected_summary = "User is implementing authentication features including login forms, password validation, and JWT tokens";
    
    // Generate embeddings for both summaries
    let generated_embedding = search_engine.embed_text(&generated_summary).await?;
    let expected_embedding = search_engine.embed_text(&expected_summary).await?;
    
    // Calculate cosine similarity
    let similarity = cosine_similarity(&generated_embedding, &expected_embedding);
    
    // Assert that summaries are reasonably similar (threshold can be tuned)
    assert!(similarity > 0.6, "Summary similarity {} is below threshold 0.6", similarity);
    
    println!("Generated: {}", generated_summary);
    println!("Expected: {}", expected_summary);
    println!("Similarity: {:.3}", similarity);
    
    Ok(())
}

/// Test conversation ID generation consistency
#[tokio::test]
async fn test_conversation_id_consistency() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let storage_dir = temp_dir.path().to_path_buf();
    
    // Create multiple trackers in the same directory
    let tracker1 = ConversationTracker::new(storage_dir.clone()).await?;
    let tracker2 = ConversationTracker::new(storage_dir).await?;
    
    // Should have the same conversation ID (based on working directory)
    assert_eq!(tracker1.get_conversation_id(), tracker2.get_conversation_id());
    
    Ok(())
}

/// Test message history limits
#[tokio::test]
#[ignore] // Requires Ollama to be running
async fn test_message_history_limits() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let storage_dir = temp_dir.path().to_path_buf();
    
    let mut tracker = ConversationTracker::new(storage_dir).await?;
    
    // Send more messages than the history limit (10)
    for i in 0..15 {
        tracker.process_user_message(&format!("Message number {}", i)).await?;
    }
    
    // Should only keep the last 10 messages
    assert_eq!(tracker.get_message_history().len(), 10);
    assert_eq!(tracker.get_message_history().back().unwrap(), "Message number 14");
    assert_eq!(tracker.get_message_history().front().unwrap(), "Message number 5");
    
    Ok(())
}
