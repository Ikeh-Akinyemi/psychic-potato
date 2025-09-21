# RAG Agent Comparison: LangChain vs. Vanilla `fetch`

This project provides a side-by-side implementation of a simple Retrieval-Augmented Generation (RAG) agent to demonstrate the trade-offs between using a high-level abstraction like **LangChain.js** and a first-principles approach using the native **`fetch` API**.

The goal is to show how the same functionality can be achieved with both methods, highlighting the differences in complexity, transparency, dependencies, and control.

## Implementations

This repository contains two distinct implementations:

1.  **Langchain implementation (`index.ts`)**: A RAG agent built using the LangChain.js library. It showcases the "black box" approach, where library-specific abstractions handle the core logic.
2.  **Vanilla `fetch()` implementation (`app.ts`)**: The same RAG agent built from scratch using only the `fetch` API for all interactions with the OpenAI API. This demonstrates a transparent, dependency-free approach.

## Prerequisites

Before you begin, ensure you have the following installed:

* [Node.js](https://nodejs.org/) (v18 or newer)
* An [OpenAI API Key](https://platform.openai.com/api-keys)

## Getting Started

Follow these steps to set up and run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Ikeh-Akinyemi/psychic-potato.git
cd psychic-potato
````

### 2\. Install Dependencies

This will install the necessary packages for both implementations (`langchain`, `dotenv`, `ts-node`, etc.).

```bash
npm install
```

### 3\. Set Up Environment Variables

Create a `.env.local` file in the root of the project:

```bash
touch .env.local
```

Open the `.env.local` file and add your OpenAI API key:

```
OPENAI_API_KEY="sk-..."
```

## Running the Implementations

You can run each implementation separately to see the output.

### Run the LangChain Implementation

```bash
npx ts-node index.ts
```

### Run the Vanilla `fetch` Implementation

```bash
npx ts-node app.ts
```

For both scripts, the expected output will be a final answer to the question based on the provided documents:

```text
Question: What is the scientific name for a cat?

Found Context:
The scientific name for the domestic cat is Felis catus.
The cat, a small carnivorous mammal, is often kept as a pet.

Final Answer:
Felis catus.
```

## How It Works

### LangChain Implementation

This version abstracts the entire RAG process into a `RunnableSequence`.

1.  It initializes models and a `MemoryVectorStore` using LangChain's helpers.
2.  Documents are added to the vector store, which handles embedding and indexing internally.
3.  A `retriever` is created to find relevant documents.
4.  The entire flow—retrieval, prompt formatting, model query, and output parsing—is defined in a single "chain."
5.  Invoking the chain executes the entire process, hiding the underlying API calls.

### Vanilla `fetch` Implementation

This version breaks the RAG process into explicit, transparent steps.

1.  **`getEmbedding(text)`**: A function that makes a direct `fetch` call to the OpenAI embeddings API.
2.  **`findSimilarDocuments(embedding)`**: An in-memory vector search that calculates the cosine similarity between the query embedding and the pre-computed document embeddings.
3.  **`getAnswerFromLLM(question, context)`**: A function that constructs the final prompt and makes a direct `fetch` call to the OpenAI chat completions API.
4.  The `main` function orchestrates these simple, independent functions to achieve the final result.
