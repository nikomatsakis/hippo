//! Conversation tracking for contextual memory retrieval
//!
//! This module implements conversation monitoring that maintains a rolling summary
//! of "what the user is doing right now" using local LLMs via ONNX Runtime.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::fs;

use crate::local_model::{LocalLLM, ModelVariant};

/// Maximum number of recent messages to keep in memory
const MAX_MESSAGE_HISTORY: usize = 10;

/// Default model variant for conversation summarization
const DEFAULT_MODEL: ModelVariant = ModelVariant::Qwen25_0_5B;

/// Conversation context state that persists across sessions
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationContext {
    /// Unique identifier for this conversation (based on working directory)
    pub conversation_id: String,
    /// Current contextual summary of what the user is doing
    pub current_summary: String,
    /// Recent user messages for context
    pub message_history: VecDeque<String>,
    /// When this context was last updated
    pub last_updated: DateTime<Utc>,
}

impl ConversationContext {
    /// Create a new conversation context
    pub fn new(conversation_id: String) -> Self {
        Self {
            conversation_id,
            current_summary: "User has started a new conversation.".to_string(),
            message_history: VecDeque::with_capacity(MAX_MESSAGE_HISTORY),
            last_updated: Utc::now(),
        }
    }
}

/// Conversation tracker that maintains contextual awareness using local LLMs
#[derive(Debug)]
pub struct ConversationTracker {
    /// Local LLM for generating summaries
    llm: LocalLLM,
    /// Current conversation context
    context: ConversationContext,
    /// Directory where conversation states are persisted
    storage_dir: PathBuf,
}

impl ConversationTracker {
    /// Create a new conversation tracker
    pub async fn new(storage_dir: PathBuf) -> Result<Self> {
        tracing::info!(
            "Initializing conversation tracker in: {}",
            storage_dir.display()
        );

        // Ensure storage directory exists
        fs::create_dir_all(&storage_dir)
            .await
            .context("Failed to create conversation storage directory")?;
        tracing::debug!("Created conversation storage directory");

        let conversation_id = Self::generate_conversation_id(&storage_dir).await?;
        tracing::info!("Generated conversation ID: {}", conversation_id);

        // Initialize local LLM with model cache in storage directory
        let model_cache_dir = storage_dir.join("models");
        let llm = LocalLLM::new(model_cache_dir, DEFAULT_MODEL)
            .await
            .context("Failed to initialize local LLM")?;

        // Try to load existing context or create new one
        let context = Self::load_or_create_context(&storage_dir, conversation_id).await?;

        tracing::info!("Conversation tracker initialized successfully");
        Ok(Self {
            llm,
            context,
            storage_dir,
        })
    }

    /// Generate a conversation ID based on current working directory
    async fn generate_conversation_id(storage_dir: &Path) -> Result<String> {
        let cwd = std::env::current_dir().context("Failed to get current working directory")?;

        // Sanitize the path: replace `/` with `_`, percent-encode other non-alphanumeric chars
        let sanitized_path = Self::sanitize_path(&cwd);

        // Get current timestamp in ISO format
        let now = Utc::now();
        let timestamp = now.format("%Y-%m-%dT%H:%M:%S%z").to_string();

        // Find the next available counter for this path and timestamp
        let counter = Self::find_next_counter(storage_dir, &sanitized_path, &timestamp).await?;

        Ok(format!("{}#{}#{}", sanitized_path, timestamp, counter))
    }

    /// Find the next available counter by trying to create files sequentially
    async fn find_next_counter(
        storage_dir: &Path,
        sanitized_path: &str,
        timestamp: &str,
    ) -> Result<u32> {
        // Storage directory should already exist (created in new()), so error if it doesn't
        if !storage_dir.exists() {
            anyhow::bail!(
                "Storage directory {} does not exist - was it deleted?",
                storage_dir.display()
            );
        }

        const MAX_ATTEMPTS: u32 = 99;

        for counter in 0..MAX_ATTEMPTS {
            let conversation_id = format!("{}#{}#{}", sanitized_path, timestamp, counter);
            let file_path = storage_dir.join(format!("{}.json", conversation_id));

            // Try to create the file exclusively (fails if it already exists)
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true) // Fails if file already exists
                .open(&file_path)
                .await
            {
                Ok(_file) => {
                    // Success! We've claimed this counter
                    // Note: We don't write anything to the file yet, just claim it
                    // The actual context will be written later by save_context()
                    return Ok(counter);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    // File exists, try next counter
                    continue;
                }
                Err(e) => {
                    // Some other error (permissions, disk full, etc.)
                    return Err(anyhow::anyhow!("Failed to create conversation file: {}", e));
                }
            }
        }

        anyhow::bail!(
            "Exhausted {} attempts to find available conversation counter - something is wrong",
            MAX_ATTEMPTS
        )
    }

    /// Sanitize a path for use in conversation IDs
    fn sanitize_path(path: &Path) -> String {
        let path_str = path.to_string_lossy();
        let mut result = String::new();

        for ch in path_str.chars() {
            match ch {
                '/' => result.push('_'),
                c if c.is_ascii_alphanumeric() || c == '-' => result.push(c),
                c => {
                    // Percent-encode other characters
                    for byte in c.to_string().as_bytes() {
                        result.push_str(&format!("%{:02X}", byte));
                    }
                }
            }
        }

        result
    }

    /// Load existing context or create a new one
    async fn load_or_create_context(
        storage_dir: &Path,
        conversation_id: String,
    ) -> Result<ConversationContext> {
        let context_file = storage_dir.join(format!("{}.json", conversation_id));

        if context_file.exists() {
            // Load existing context
            let content = fs::read_to_string(&context_file)
                .await
                .context("Failed to read conversation context file")?;

            let context: ConversationContext =
                serde_json::from_str(&content).context("Failed to parse conversation context")?;

            tracing::info!("Loaded existing conversation context: {}", conversation_id);
            Ok(context)
        } else {
            // Create new context
            let context = ConversationContext::new(conversation_id.clone());
            tracing::info!("Created new conversation context: {}", conversation_id);
            Ok(context)
        }
    }

    /// Save current context to disk
    async fn save_context(&self) -> Result<()> {
        let context_file = self
            .storage_dir
            .join(format!("{}.json", self.context.conversation_id));
        let content = serde_json::to_string_pretty(&self.context)
            .context("Failed to serialize conversation context")?;

        fs::write(&context_file, content)
            .await
            .context("Failed to write conversation context file")?;

        Ok(())
    }

    /// Process a user message and update conversation context (main hook)
    pub async fn process_user_message(&mut self, user_message: &str) -> Result<()> {
        tracing::debug!("Processing user message: {}", user_message);
        self.update_context(user_message).await
    }

    /// Update conversation context with a new user message
    pub async fn update_context(&mut self, user_message: &str) -> Result<()> {
        // Add message to history
        self.context
            .message_history
            .push_back(user_message.to_string());

        // Keep only recent messages
        while self.context.message_history.len() > MAX_MESSAGE_HISTORY {
            self.context.message_history.pop_front();
        }

        // Generate updated summary using local LLM
        let updated_summary = self.generate_summary(user_message).await?;
        self.context.current_summary = updated_summary;
        self.context.last_updated = Utc::now();

        // Persist to disk
        self.save_context().await?;

        Ok(())
    }

    /// Generate an updated contextual summary using local LLM
    async fn generate_summary(&mut self, new_message: &str) -> Result<String> {
        let prompt = format!(
            "You are helping track conversation context for a memory system. \
             Update the context summary to reflect what the user is currently working on.\n\n\
             Previous context: \"{}\"\n\
             Recent messages: {:?}\n\
             New message: \"{}\"\n\n\
             Provide a concise 2-3 sentence summary of what the user is currently doing. \
             Focus on their current task, problem, or goal rather than just listing topics mentioned.",
            self.context.current_summary,
            self.context.message_history.iter().collect::<Vec<_>>(),
            new_message
        );

        tracing::debug!("Generating summary with local LLM");

        let response = self
            .llm
            .generate(&prompt)
            .await
            .context("Failed to generate summary with local LLM")?;

        // Clean up the response (remove extra whitespace, limit length)
        let summary = response
            .trim()
            .lines()
            .take(3) // Max 3 lines
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(500) // Max 500 characters
            .collect();

        tracing::debug!("Generated summary: {}", summary);
        Ok(summary)
    }

    /// Get the current conversation summary
    pub fn get_current_summary(&self) -> &str {
        &self.context.current_summary
    }

    /// Get the conversation ID
    pub fn get_conversation_id(&self) -> &str {
        &self.context.conversation_id
    }

    /// Get recent message history
    pub fn get_message_history(&self) -> &VecDeque<String> {
        &self.context.message_history
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[tokio::test]
    async fn test_conversation_id_generation() {
        let temp_dir = TempDir::new().unwrap();
        let storage_dir = temp_dir.path();

        let id = ConversationTracker::generate_conversation_id(storage_dir)
            .await
            .unwrap();
        println!("Generated conversation ID: {}", id);

        // Should contain sanitized path, timestamp, and counter
        let parts: Vec<&str> = id.split('#').collect();
        assert_eq!(parts.len(), 3, "ID should have 3 parts separated by #");

        // First part should be sanitized path (no slashes)
        assert!(
            !parts[0].contains('/'),
            "Sanitized path should not contain slashes"
        );

        // Second part should be timestamp (contains T and timezone)
        assert!(parts[1].contains('T'), "Should contain ISO timestamp");

        // Third part should be counter (numeric)
        assert!(parts[2].parse::<u32>().is_ok(), "Counter should be numeric");
        assert_eq!(parts[2], "0", "First conversation should have counter 0");
    }

    #[tokio::test]
    async fn test_counter_increment() {
        let temp_dir = TempDir::new().unwrap();
        let storage_dir = temp_dir.path();

        // Create some fake conversation files to test counter logic
        let sanitized_path = "_Users_test_project";
        let timestamp = "2025-08-03T10:00:00+0000";

        // Create files with counters 0, 1, 3 (missing 2)
        let files = [
            format!("{}#{}#0.json", sanitized_path, timestamp),
            format!("{}#{}#1.json", sanitized_path, timestamp),
            format!("{}#{}#3.json", sanitized_path, timestamp),
        ];

        for file in &files {
            let file_path = storage_dir.join(file);
            fs::write(&file_path, "{}").await.unwrap();
        }

        // The next counter should be 2 (first available slot)
        let next_counter =
            ConversationTracker::find_next_counter(storage_dir, sanitized_path, timestamp)
                .await
                .unwrap();
        assert_eq!(next_counter, 2);

        // Test with empty directory
        let empty_dir = temp_dir.path().join("empty");
        fs::create_dir_all(&empty_dir).await.unwrap();
        let counter = ConversationTracker::find_next_counter(&empty_dir, sanitized_path, timestamp)
            .await
            .unwrap();
        assert_eq!(counter, 0);

        // Test with non-existent directory (should error now)
        let nonexistent_dir = temp_dir.path().join("nonexistent");
        let result =
            ConversationTracker::find_next_counter(&nonexistent_dir, sanitized_path, timestamp)
                .await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("does not exist"));
    }

    #[test]
    fn test_path_sanitization() {
        use std::path::PathBuf;

        // Test basic path sanitization
        let path = PathBuf::from("/Users/nikomat/dev/hippo");
        let sanitized = ConversationTracker::sanitize_path(&path);
        assert_eq!(sanitized, "_Users_nikomat_dev_hippo");

        // Test special characters
        let path = PathBuf::from("/path/with spaces/and@symbols");
        let sanitized = ConversationTracker::sanitize_path(&path);
        assert!(sanitized.contains("_path_with"));
        assert!(sanitized.contains("%20")); // space should be percent-encoded
        assert!(sanitized.contains("%40")); // @ should be percent-encoded

        // Test that alphanumeric and hyphens are preserved
        let path = PathBuf::from("/test-123/abc");
        let sanitized = ConversationTracker::sanitize_path(&path);
        assert_eq!(sanitized, "_test-123_abc");
    }

    #[tokio::test]
    async fn test_context_persistence() {
        let temp_dir = TempDir::new().unwrap();
        let storage_dir = temp_dir.path().to_path_buf();

        // Create context and save it
        let conversation_id = "test_conversation".to_string();
        let mut context = ConversationContext::new(conversation_id.clone());
        context.current_summary = "Test summary".to_string();

        let context_file = storage_dir.join(format!("{}.json", conversation_id));
        let content = serde_json::to_string_pretty(&context).unwrap();
        fs::write(&context_file, content).await.unwrap();

        // Load it back
        let loaded_context =
            ConversationTracker::load_or_create_context(&storage_dir, conversation_id)
                .await
                .unwrap();
        assert_eq!(loaded_context.current_summary, "Test summary");
    }

    #[tokio::test]
    async fn test_conversation_tracker_creation_fails_gracefully() {
        let temp_dir = TempDir::new().unwrap();
        let storage_dir = temp_dir.path().to_path_buf();

        // Should fail gracefully since LocalLLM creation will fail
        let result = ConversationTracker::new(storage_dir).await;
        assert!(result.is_err());

        // But should fail at the LocalLLM creation step
        let error_msg = result.unwrap_err().to_string();
        assert!(error_msg.contains("Failed to initialize local LLM"));
    }
}
