//! Conversation tracking for contextual memory retrieval
//!
//! This module implements conversation monitoring that maintains a rolling summary
//! of "what the user is doing right now" using local LLMs via Ollama.

use std::collections::{hash_map::DefaultHasher, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use ollama_rs::{generation::completion::request::GenerationRequest, Ollama};
use serde::{Deserialize, Serialize};
use tokio::fs;

/// Maximum number of recent messages to keep in memory
const MAX_MESSAGE_HISTORY: usize = 10;

/// Default model to use for conversation summarization
const DEFAULT_MODEL: &str = "llama3.2:1b";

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
pub struct ConversationTracker {
    /// Ollama client for local LLM communication
    ollama: Ollama,
    /// Current conversation context
    context: ConversationContext,
    /// Directory where conversation states are persisted
    storage_dir: PathBuf,
    /// Model name to use for summarization
    model: String,
}

impl ConversationTracker {
    /// Create a new conversation tracker
    pub async fn new(storage_dir: PathBuf) -> Result<Self> {
        tracing::info!("Initializing conversation tracker in: {}", storage_dir.display());
        
        let conversation_id = Self::generate_conversation_id()?;
        tracing::info!("Generated conversation ID: {}", conversation_id);
        
        let ollama = Ollama::default();
        
        // Ensure storage directory exists
        fs::create_dir_all(&storage_dir).await
            .context("Failed to create conversation storage directory")?;
        tracing::debug!("Created conversation storage directory");
        
        // Try to load existing context or create new one
        let context = Self::load_or_create_context(&storage_dir, conversation_id).await?;
        
        tracing::info!("Conversation tracker initialized successfully");
        Ok(Self {
            ollama,
            context,
            storage_dir,
            model: DEFAULT_MODEL.to_string(),
        })
    }
    
    /// Generate a conversation ID based on current working directory
    fn generate_conversation_id() -> Result<String> {
        let cwd = std::env::current_dir()
            .context("Failed to get current working directory")?;
        
        // Hash the working directory path for consistency
        let mut hasher = DefaultHasher::new();
        cwd.hash(&mut hasher);
        let dir_hash = hasher.finish();
        
        Ok(format!("wd_{:x}", dir_hash))
    }
    
    /// Load existing context or create a new one
    async fn load_or_create_context(
        storage_dir: &Path,
        conversation_id: String,
    ) -> Result<ConversationContext> {
        let context_file = storage_dir.join(format!("{}.json", conversation_id));
        
        if context_file.exists() {
            // Load existing context
            let content = fs::read_to_string(&context_file).await
                .context("Failed to read conversation context file")?;
            
            let context: ConversationContext = serde_json::from_str(&content)
                .context("Failed to parse conversation context")?;
            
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
        let context_file = self.storage_dir.join(format!("{}.json", self.context.conversation_id));
        let content = serde_json::to_string_pretty(&self.context)
            .context("Failed to serialize conversation context")?;
        
        fs::write(&context_file, content).await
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
        self.context.message_history.push_back(user_message.to_string());
        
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
    
    /// Generate an updated contextual summary using the local LLM
    async fn generate_summary(&self, new_message: &str) -> Result<String> {
        let prompt = format!(
            "Previous context: \"{}\"\n\
             Recent messages: {:?}\n\
             New message: \"{}\"\n\
             \n\
             Update the context summary (2-3 sentences max) describing what the user is currently doing:",
            self.context.current_summary,
            self.context.message_history.iter().collect::<Vec<_>>(),
            new_message
        );
        
        let request = GenerationRequest::new(self.model.clone(), prompt);
        
        let response = self.ollama.generate(request).await
            .context("Failed to generate summary with Ollama")?;
        
        // Clean up the response (remove extra whitespace, limit length)
        let summary = response.response
            .trim()
            .lines()
            .take(3) // Max 3 lines
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(500) // Max 500 characters
            .collect();
        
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
        let id = ConversationTracker::generate_conversation_id().unwrap();
        assert!(id.starts_with("wd_"));
        assert!(id.len() > 3);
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
        let loaded_context = ConversationTracker::load_or_create_context(&storage_dir, conversation_id).await.unwrap();
        assert_eq!(loaded_context.current_summary, "Test summary");
    }
}
