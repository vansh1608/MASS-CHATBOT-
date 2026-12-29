# MASS QA Technical Intelligence Platform

[![Qdrant](https://img.shields.io/badge/Qdrant-3072d%20Frozen-red.svg?logo=qdrant)](https://qdrant.tech)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Architecture](https://img.shields.io/badge/Architecture-QA%20Intelligence-orange.svg)](DOCS/01_SYSTEM_ARCHITECTURE.md)

An enterprise-grade, safety-critical **QA Technical Intelligence Platform** designed for downstream oil refineries, petrochemical processing plants, and energy infrastructure.

Combines **Multimodal Hybrid RAG (3072-dim Qdrant + BM25 + FlashRank)** with **Safety Interlocks, Execution Budgeting, and Human-in-the-Loop (HITL) Governance**.

---

## 🏗️ System Architecture Topology

```mermaid
flowchart TD
    subgraph INGRESS ["1. Ingress & Client Layer"]
        USER["👤 Operators / Supervisors / Engineers"]
        STREAMLIT["Streamlit Operations UI (:8501)<br/>• Operations QA Chat & SSE Streaming<br/>• HITL Governance Center<br/>• Telemetry & Audit Logs"]
        USER --> STREAMLIT
    end

    subgraph GATEWAY ["2. FastAPI API Gateway (:8000)"]
        STREAMLIT -->|REST / SSE Stream| FASTAPI["FastAPI API Layer<br/>• Gateway Correlation ID Middleware<br/>• JWT Bearer Authentication & RBAC<br/>• Sliding-Window Rate Limiting"]
    end

    subgraph HARNESS ["3. AI Harness & Safety Governance"]
        FASTAPI --> HARNESS_CONTAINER["AI Harness Container<br/>• Pre/Post Execution Governance<br/>• Execution Budget & Loop Detector<br/>• Safety Interlock Refusal Guard<br/>• Secret & Token Masking"]
    end

    subgraph ORCHESTRATION ["4. Agent Mesh & Routing"]
        HARNESS_CONTAINER --> ROUTER{"IntentRouter<br/>(<1ms Deterministic Classification)"}
        ROUTER -->|Intent: QA| QA_AGENT["QAAgentAdapter<br/>(Technical QA Agent)"]
        ROUTER -->|Intent: LOOP| LOOP_AGENT["LoopEngineeringAgent<br/>(ISA-5.1 Signal Tracing)"]
        ROUTER -->|Intent: HIGH_RISK| REFUSAL["🛑 Safety Refusal<br/>(Prohibits Physical Plant Control)"]
    end

    subgraph RETRIEVAL_PIPELINE ["5. Frozen Multimodal Hybrid RAG V2"]
        QA_AGENT --> HYBRID["Hybrid Retriever Engine<br/>• Dense: Qdrant Cloud (3072d, 2,079 points, FROZEN)<br/>• Sparse: Local Okapi BM25 Index<br/>• Fusion: Reciprocal Rank Fusion (RRF, k=60)<br/>• Rerank: FlashRank Cross-Encoder (MiniLM-L-6-v2)<br/>• Gate: Anti-Hallucination Evidence Checker"]
        HYBRID --> LLM_GATEWAY["Resilient LLM Gateway<br/>(Gemini 2.5 Flash / Groq Portkey Fallback)"]
    end

    LLM_GATEWAY --> STREAMLIT
```

---

## ⚡ Key Capabilities & Core Components

### 1. Multimodal Hybrid RAG QA Engine (`qa_technical_agent`)
- **Dual Retrieval**: Parallel execution of dense semantic search against Qdrant (3072-dim embeddings) and sparse keyword search via BM25 on disk.
- **Reciprocal Rank Fusion (RRF)**: Merges dense and lexical results ($k=60$) to boost documents matching both semantics and exact equipment tags (e.g., `P-101`, `CDU-101`).
- **FlashRank Cross-Encoder**: Reranks top candidates locally using `ms-marco-MiniLM-L-6-v2`.
- **Anti-Hallucination Gatekeeper**: `EvidenceChecker` enforces a 4-tier confidence evaluation (`HIGH`, `MEDIUM`, `LOW`, `INSUFFICIENT`); automatically abstains if evidence is lacking.
- **Frozen Qdrant Invariant**: Collection `mass_qa_multimodal` (2,079 points, 3072 dimensions, Cosine) is permanently frozen and immutable.

### 2. Production AI Harness & Safety Interlocks
- **Autonomous Control Refusal**: Permanent safety interlock automatically blocks and refuses any autonomous physical equipment actuation commands (e.g., *"Trip pump P-101"*).
- **Execution Budgeting & Loop Prevention**: Limits tool invocation depth (Max Depth: 5, Max Steps: 15) and detects repeating tool cycles.
- **Secret Redaction**: Automatically masks API keys, JWT bearer tokens, and credentials in execution traces and logs.

### 3. Human-in-the-Loop (HITL) Governance Center
- **Deterministic Risk Matrix**: Evaluates operational risk levels.
- **Approval Lifecycle**: `/approvals` routes for supervisor authorization, rejection with mandatory operational reason, return for rework, and expiration tracking.

### 4. Production FastAPI Gateway & Real-Time SSE
- **Streaming**: Server-Sent Events (`/query/stream`) yielding incremental text tokens, citation objects, and telemetry metadata.
- **Security & RBAC**: JWT Bearer token authentication supporting 7 operational personas (`CONSOLE_OPERATOR`, `SHIFT_SUPERVISOR`, `INCOMING_OPERATOR`, `FIELD_OPERATOR`, `OPERATIONS_ENGINEER`, `HSE_REPRESENTATIVE`, `ADMIN`).
- **Observability**: Distributed tracing with **Pydantic Logfire** and correlation ID propagation.
