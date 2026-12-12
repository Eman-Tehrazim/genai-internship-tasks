# Generative AI Internship Tasks — Arch Technologies

This repository contains Generative AI notebooks and scripts developed and executed in **Google Colab** during my Generative AI Internship at **Arch Technologies**.

## Overview & Results Summary

| Task | Project | Core Stack | Observed Results & Resource Usage |
| :--- | :--- | :--- | :--- |
| **Task 1** | Streamlit Interface for Ollama LLM | Python, Streamlit, Ollama (`llama3.2:1b`), Requests | Interactive chat UI with streaming replies, conversation history panel, model selector, and reset button |
| **Task 2** | Medical Fine-Tuning with QLoRA | Unsloth, Hugging Face (`Transformers`, `PEFT`, `TRL`), PyTorch | Fine-tuned `Llama-3.2-3B-Instruct` (4-bit, LoRA `r=16`, 0.75% params trained) on 3,000 medical Q&A pairs; ~12.49 min training, final loss `0.8087`, peak reserved VRAM `2.787 GB` on Tesla T4 |
| **Task 3** | RAG with Unsloth 4-Bit Quantization | Unsloth (`Llama-3.2-3B-Instruct` 4-bit), LangChain, `all-MiniLM-L6-v2` (CPU), FAISS | Indexed 5 chunks (`k=2` retrieval); answered in-context queries, refused unsupported salary query, peak VRAM `2.39 GB / 15.00 GB` |
| **Task 4** | Speech-to-Reasoning Pipeline | `gTTS`, `openai/whisper-small` (FP16, CUDA), Unsloth (`Qwen2.5-7B-Instruct` 4-bit), PyTorch | Transcribed generated bakery word problem, cleared Whisper GPU memory (`0.48 GB` → `0.01 GB`), solved for `$180`, peak VRAM `5.33 GB / 15.00 GB` |

---

## Project Details

### 1. Streamlit Interface for an Ollama-Hosted LLM (`Task1_Ollama_Streamlit_Chat.ipynb` / `app.py`)
* **Objective:** Build a web chat interface connected to an Ollama-served LLM with conversation history and reset functionality.
* **Workflow:** Installed Ollama and pulled `llama3.2:1b` on a Colab runtime, queried `/api/tags` for installed models, streamed `/api/chat` responses token-by-token, and managed chat state and history in Streamlit (`st.session_state`).

### 2. Medical Fine-Tuning with QLoRA Using Unsloth (`Task2_Medical_QLoRA_FineTuning.ipynb`)
* **Dataset & Model:** 3,000 sampled Q&A pairs from `medalpaca/medical_meadow_medical_flashcards` with 4-bit `unsloth/Llama-3.2-3B-Instruct-bnb-4bit` on a Google Colab Tesla T4 GPU.
* **Workflow:** Attached LoRA adapters (`r=16`, `lora_alpha=16`), formatted prompts with the chat template, trained for 1 epoch (375 steps, effective batch size 8, `paged_adamw_8bit`, learning rate `2e-4`), tracked VRAM/runtime, saved adapter weights, and tested clinical queries.

### 3. RAG with Unsloth Dynamic 4-Bit Quantization (`Task3_RAG_Unsloth_4Bit.ipynb`)
* **Stack:** 4-bit `unsloth/Llama-3.2-3B-Instruct-unsloth-bnb-4bit`, `RecursiveCharacterTextSplitter` (`chunk_size=250`, `chunk_overlap=40`), `sentence-transformers/all-MiniLM-L6-v2` embeddings on CPU, and FAISS vector store (`k=2`).
* **Workflow:** Chunked sample domain documents into 5 chunks, built a FAISS retriever, enforced grounded context-only prompting with refusal on missing context, and measured peak VRAM (`2.39 GB` out of `15.00 GB`).

### 4. Speech-to-Reasoning Pipeline with Whisper and Quantized LLM (`Task4_Speech_to_Reasoning_Whisper_Qwen.ipynb`)
* **Stack:** `gTTS`, `openai/whisper-small` (`torch.float16` on CUDA), manual cleanup (`del`, `gc.collect()`, `torch.cuda.empty_cache()`), and 4-bit `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`.
* **Workflow:** Generated `sample_query.mp3` for a bakery word problem, transcribed audio via Whisper, released Whisper GPU memory before loading quantized Qwen2.5-7B-Instruct, generated step-by-step reasoning (`$180`), and logged peak VRAM (`5.33 GB` out of `15.00 GB`).

---

## Tools & Environment
* **Environment:** Google Colab (Python 3, Tesla T4 GPU)
* **LLM & Fine-Tuning:** Unsloth, Hugging Face (`Transformers`, `Datasets`, `PEFT`, `TRL`), PyTorch, Ollama
* **Retrieval & Speech:** LangChain, FAISS, Sentence-Transformers (`all-MiniLM-L6-v2`), `gTTS`, Whisper (`openai/whisper-small`), Streamlit
