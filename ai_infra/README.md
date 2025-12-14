# AI Infrastructure Screening: Mini Project

## Overview

Design and implement a Kubernetes cluster with the following components for a model serving and training simulation system.

## Architecture Requirements

### 1. Inference Server Cluster

Build an inference service consisting of **at least 2 replicas ** that function as inference servers with the following capabilities:

- **Prompt Processing**: Take in prompts and generate responses
- **Model Version Tracking**: Include a response header indicating which model version was used for generation
- **Hot Model Reload**: Support receiving and loading new model weights without requiring a server restart

> **Note**: You may use any open-source serving engine (e.g., vLLM, SGLang, TGI) or create your own implementation.

### 2. Fake Trainer Server

Implement a simulated trainer server that:

- Sends prompt requests to the inference server cluster
- Emits new model weight updates to the inference servers

## Requirements

### Functional Requirements

1. **Model Version in Response**: The inference server response must include the model version it is generating against (e.g., via response header or metadata)

2. **Zero-Downtime Model Updates**: You **cannot** restart the inference server to swap the model. Model updates must happen in-place while the server continues serving requests.

3. **Synchronized Replicas**: Both inference server replicas must be treated equally:
   - Load balanced for incoming requests (equal distribution)
   - Receive and apply weight updates simultaneously

### Environment Requirements

4. **Local Development**: If cloud provider access is unavailable, you may use **minikube** for local Kubernetes development.

5. **CPU Fallback**: If no GPU is available, configure **SGLang** or **vLLM** to run in CPU-only mode.

## Deliverables

Please submit one of the following:

- **Executable Implementation**: A working solution with Kubernetes manifests, Dockerfiles, and source code
- **Detailed Technical Proposal**: A comprehensive design document outlining your architecture, component interactions, and implementation approach

## Submission

Email your submission (or any questions) to [recruiting@goaly.ai](mailto:recruiting@goaly.ai)

---

## Evaluation Criteria

- System design and architecture decisions
- Kubernetes best practices
- Handling of concurrent model updates across replicas
- Error handling and edge cases
- Code quality and documentation

