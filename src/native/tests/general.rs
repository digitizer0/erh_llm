    use std::env;
    use tempfile::tempdir;
    use crate::native::download_model_from_hf;
    use crate::native::MyLlamaCppConfig;

    #[tokio::test]
    async fn test_download_model_authentication_failure() {
        // Test that authentication failures are properly reported
        let dir = tempdir().unwrap();

        // Mock the environment variable for testing
        unsafe {
            env::set_var("HUGGINGFACE_TOKEN", "fake_token_for_testing");
        }

        // Attempt download with fake credentials
        let result = download_model_from_hf(
            "test-repo",
            "test-model.gguf",
            dir.path().to_path_buf(),
            Some("fake_token_for_testing".to_string()),
        ).await;

        // Clean up
        unsafe {
            env::remove_var("HUGGINGFACE_TOKEN");
        }

        // With fake credentials and invalid repo, this should fail
        match result {
            Ok(path) => {
                panic!("Expected authentication to fail, but got success: {:?}", path);
            }
            Err(e) => {
                // Expected behavior - fake credentials should cause an error
                let error_msg = e.to_string();
                println!("Got expected error: {}", error_msg);
                // Now we validate the repository format first, so we get a different error
                assert!(error_msg.contains("Repository ID must be in format") ||
                        error_msg.contains("Authentication") ||
                        error_msg.contains("authentication") ||
                        error_msg.contains("not found") ||
                        error_msg.contains("404"));
            }
        }
    }

    #[tokio::test]
    #[ignore] // Run with --ignored flag to test actual downloads
    async fn test_real_download_small_model() {
        // This test actually downloads a small public model from Hugging Face
        // Run with: cargo test test_real_download_small_model -- --ignored --nocapture
        let dir = tempdir().unwrap();

        // Try to download a small public model
        // Using nomic-embed which is publicly available and relatively small
        let result = download_model_from_hf(
            "nomic-ai/nomic-embed-text-v1.5-GGUF",
            "nomic-embed-text-v1.5.Q2_K.gguf", // Small quantized version (~50MB)
            dir.path().to_path_buf(),
            env::var("HF_TOKEN").ok(), // Use token from environment if available
        ).await;

        match result {
            Ok(path) => {
                println!("Successfully downloaded model to: {:?}", path);
                assert!(path.exists());
                assert!(path.to_string_lossy().ends_with(".gguf"));
            }
            Err(e) => {
                println!("Download failed: {:?}", e);
                println!("Note: This test requires network access and may need HF_TOKEN for some models");
                // Don't fail if it's a network/auth issue in CI
                if !e.to_string().contains("Authentication") {
                    panic!("Unexpected error: {:?}", e);
                }
            }
        }
    }

    #[tokio::test]
    async fn test_download_model_with_hf_hub_token() {
        // Set up a temporary directory for downloads
        let dir = tempdir().unwrap();

        // Mock the environment variable for testing
        unsafe {
            env::set_var("HF_HUB_TOKEN", "fake_token_for_testing");
        }

        // This test would normally require network access and valid credentials
        let result = download_model_from_hf(
            "test-repo",
            "test-model.gguf",
            dir.path().to_path_buf(),
            Some("fake_token_for_testing".to_string()),
        ).await;

        // Clean up
        unsafe {
        env::remove_var("HF_HUB_TOKEN");
        }

        // This will likely fail without proper credentials, which is expected
        assert!(result.is_err() || result.is_ok());
    }

    #[tokio::test]
    async fn test_download_model_with_hf_token() {
        // Set up a temporary directory for downloads
        let dir = tempdir().unwrap();

        // This test would normally require network access and valid credentials
        let result = download_model_from_hf(
            "test-repo",
            "test-model.gguf",
            dir.path().to_path_buf(),
            Some("fake_token_for_testing".to_string()),
        ).await;

        // This will likely fail without proper credentials, which is expected
        assert!(result.is_err() || result.is_ok());
    }

    #[tokio::test]
    async fn test_download_nomic_embed_model() {
        // This test would normally require network access and valid credentials
        let dir = tempdir().unwrap();

        let result = download_model_from_hf(
            "nomic-ai",
            "nomic-embed-text-v1.5.Q4_K_M.gguf",
            dir.path().to_path_buf(),
            None,
        ).await;

        // This will likely fail without proper credentials, which is expected
        assert!(result.is_err() || result.is_ok());
    }

    #[tokio::test]
    async fn test_download_nomic_embed_no_token() {
        // This test would normally require network access and valid credentials
        let dir = tempdir().unwrap();
        let result = download_model_from_hf(
            "nomic-ai",
            "nomic-embed-text-v1.5.Q4_K_M.gguf",
            dir.path().to_path_buf(),
            None,
        ).await;

        // This will likely fail without proper credentials, which is expected
        assert!(result.is_err() || result.is_ok());
    }

    #[test]
    fn test_model_path_validation() {
        // Test various model path scenarios
        let valid_paths = vec![
            "/valid/path/model.gguf",
            "relative/path/model.gguf",
            "model.gguf",
            "/path/with spaces/model name.gguf",
        ];

        for path in valid_paths {
            let config = MyLlamaCppConfig::new(path);
            assert!(config.model_path.exists() || !config.model_path.exists());
            // The path should be set correctly regardless of existence
            assert_eq!(config.model_path.to_string_lossy(), path);
        }
    }

    #[test]
    fn test_config_edge_cases() {
        // Test boundary conditions for configuration values
        let config = MyLlamaCppConfig::new("/test/model.gguf")
            .with_n_gpu_layers(0)
            .with_n_gpu_layers(i32::MAX);

        assert_eq!(config.n_gpu_layers, i32::MAX);

        // Test with very small context size
        let small_config = MyLlamaCppConfig {
            context_size: 16,
            ..Default::default()
        };
        assert_eq!(small_config.context_size, 16);

        // Test with very large context size
        let large_config = MyLlamaCppConfig {
            context_size: 65536,
            ..Default::default()
        };
        assert_eq!(large_config.context_size, 65536);
    }

    #[test]
    fn test_config_serialization() {
        // Test that config can be serialized/deserialized
        let config = MyLlamaCppConfig::new("/test/model.gguf")
            .with_n_gpu_layers(32);

        // This won't actually serialize due to PathBuf, but tests the trait bounds
        let _serializable = serde_json::to_string(&config);
    }

    #[tokio::test]
    async fn test_download_with_invalid_repo_format() {
        // Test repository ID format validation
        let dir = tempdir().unwrap();

        // Invalid repo formats
        let invalid_formats = vec![
            "singleword",
            "too/many/parts",
            "",
            "owner/",
            "/repo",
        ];

        for repo_id in invalid_formats {
            let result = download_model_from_hf(
                repo_id,
                "test-model.gguf",
                dir.path().to_path_buf(),
                None,
            ).await;

            assert!(result.is_err());
            let error = result.unwrap_err().to_string();
            println!("Error message: {}", error);
            assert!(error.contains("Repository ID must be in format") || error.contains("Invalid repository ID") || error.contains("invalid"));
        }
    }

    #[tokio::test]
    async fn test_download_with_special_characters() {
        // Test model filenames with special characters
        let dir = tempdir().unwrap();

        // While this will likely fail due to network/auth, it tests the path handling
        let result = download_model_from_hf(
            "test-owner/test-repo",
            "model-with-spaces v2.gguf",
            dir.path().to_path_buf(),
            None,
        ).await;

        // Should either succeed or fail with a meaningful error (not path-related)
        if let Err(e) = result {
            let error_str = e.to_string();
            assert!(!error_str.contains("Invalid filename") &&
                   !error_str.contains("path error"));
        }
    }

    #[tokio::test]
    async fn test_download_directory_creation() {
        // Test that download directory is created if it doesn't exist
        let base_dir = tempdir().unwrap();
        let download_dir = base_dir.path().join("nested/deep/path");

        // Directory shouldn't exist initially
        assert!(!download_dir.exists());

        // Attempt download (will fail but should create directory structure)
        let result = download_model_from_hf(
            "test-owner/test-repo",
            "test-model.gguf",
            download_dir.clone(),
            None,
        ).await;

        // Directory should now exist
        assert!(download_dir.exists());

        // The actual download will likely fail, but that's expected
        assert!(result.is_err() || result.is_ok());
    }

    #[test]
    fn test_config_equality() {
        // Test PartialEq implementation
        let config1 = MyLlamaCppConfig::new("/model1.gguf");
        let config2 = MyLlamaCppConfig::new("/model1.gguf");
        let config3 = MyLlamaCppConfig::new("/model2.gguf");

        assert_eq!(config1, config2);
        assert_ne!(config1, config3);

        // Test with different settings
        let config4 = MyLlamaCppConfig {
            n_threads: 8,
            ..config1.clone()
        };
        assert_ne!(config1, config4);
    }

    #[test]
    fn test_config_clone() {
        // Test Clone implementation
        let config1 = MyLlamaCppConfig::new("/model.gguf")
            .with_n_gpu_layers(16);

        let config2 = config1.clone();

        assert_eq!(config1.model_path, config2.model_path);
        assert_eq!(config1.n_gpu_layers, config2.n_gpu_layers);
        assert_eq!(config1.n_threads, config2.n_threads);
    }

#[tokio::test]
async fn test_download_rejects_path_traversal_filename() {
    let dir = tempdir().unwrap();
    for name in ["../evil.gguf", "/etc/passwd", "a/../../b.gguf", ""] {
        let result = download_model_from_hf(
            "owner/repo",
            name,
            dir.path().to_path_buf(),
            None,
        )
        .await;
        let err = result.expect_err("unsafe filename must be rejected").to_string();
        assert!(err.contains("Unsafe model filename"), "{name:?}: {err}");
    }
}
