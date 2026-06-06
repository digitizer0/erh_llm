# ERH_LLM Agent Guide

## Project Overview

`erh_llm` is a Rust-based library and toolkit designed to facilitate interactions with large language models (LLMs) in retrieval-augmented generation (RAG) and conversational AI scenarios. The system provides:

1. **Embedding Generation**: Unified interface for generating embeddings using various backends (Ollama, llama-cpp, Mistral, Anthropic)
2. **Prompt Engineering**: Utilities for crafting and managing prompts for LLM interactions
3. **Document Management**: Tools for handling documents and context in RAG workflows
4. **Memory Backends**: Pluggable storage for chat history (in-memory, MySQL, SQLite)
5. **Infrastructure**: Reproducible development environments using Nix flake and direnv
6. **Testing Framework**: Comprehensive unit and integration tests for all components

## Working with TODO.md

The [`TODO.md`](/TODO.md) file serves as the central task tracking document for the project, following this structure:

### Task Management Workflow

1. **Task Identification**:
   - All tasks are listed under "Unfinished Tasks" as checkbox items
   - Each task has a clear title and detailed requirements

2. **Task Completion**:
   - Verify no dependencies exist in other tasks
   - Implement all specified requirements
   - Add configuration options to relevant configuration files
   - Include comprehensive tests for new functionality
   - Maintain backward compatibility for API changes

3. **Task Finalization**:
   - Mark as complete with `[x]` checkbox
   - Move entire task block to "Completed Tasks" section
   - Add completion date in parentheses after title
   - Preserve original task structure

4. **Task Creation**:
   - Add new tasks to "Unfinished Tasks" section
   - Follow existing format with clear requirements
   - Include technical details and configuration needs
   - Break complex tasks into sub-items with acceptance criteria

### Key Implementation Areas

1. **Embedding Providers**:
   - Implement new providers following the `EmbeddingProvider` trait
   - Ensure consistent error handling across all providers
   - Add unit tests with mocked responses
   - Create integration tests with real API keys
   - Support both synchronous and asynchronous operations

2. **Local Model Integration**:
   - Maintain and extend `llama-cpp` integration
   - Support various model sizes and quantization levels
   - Implement proper memory management
   - Add GPU acceleration support
   - Create comprehensive performance benchmarks

3. **Infrastructure**:
   - Maintain Nix flake for reproducible environments
   - Ensure direnv integration for environment management
   - Document setup procedures
   - Add CI/CD pipelines for testing

4. **Testing**:
   - Create unit tests for all public interfaces
   - Implement integration tests for provider interactions
   - Add performance benchmarks
   - Test edge cases and error conditions
   - Maintain test coverage documentation

5. **Documentation**:
   - Add docstrings to all public items
   - Document provider-specific configurations
   - Provide usage examples
   - Maintain model download guides
   - Update README with major features

## Development Guidelines

1. **Code Organization**:
   - Group related functionality (providers, utilities, backends)
   - Maintain clear separation between components
   - Follow Rust naming conventions and best practices

2. **Configuration**:
   - Add configurable options to appropriate files
   - Provide sensible defaults
   - Document all configuration options

3. **Documentation**:
   - Add function-level docstrings with parameters and returns
   - Update README with major features
   - No additional documentation required

4. **Performance**:
   - Consider performance implications of new features
   - Implement proper queueing for resource-intensive operations
   - Include benchmarking for critical paths

5. **Security**:
   - Handle sensitive data appropriately
   - Implement proper error handling
   - Follow principle of least privilege

## Task Prioritization

When selecting tasks:

1. Prioritize core functionality (embedding providers, infrastructure)
2. Address blocking dependencies first
3. Improve reliability and maintainability (testing, documentation)
4. Focus on high-value features (new providers, performance)
5. Balance between different components (providers, utilities, backends)
