import { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { PromptTemplate } from "@langchain/core/prompts";
import { RunnableSequence } from "@langchain/core/runnables";
import { formatDocumentsAsString } from "langchain/util/document";
import type { Document } from "@langchain/core/documents";

import * as dotenv from 'dotenv';
dotenv.config({
  path: ".env.local"
});

// Initialize our models from OpenAI
const model = new ChatOpenAI({});
const embeddings = new OpenAIEmbeddings({
  model: "text-embedding-3-small",
});

// Create a simple in-memory vector store
const vectorStore = new MemoryVectorStore(embeddings);

// Add some documents to the vector store
vectorStore.addDocuments([
  { pageContent: "The cat, a small carnivorous mammal, is often kept as a pet." },
  { pageContent: "The scientific name for the domestic cat is Felis catus." },
  { pageContent: "Cats have excellent night vision, hearing, and a strong sense of smell." },
] as Array<Document<Record<string, any>>>).then(() => console.log("documents added")).catch((e) => console.error(e));

// Create a retriever to fetch relevant documents
const retriever = vectorStore.asRetriever();

// Define a prompt template to structure our input to the model
const prompt = PromptTemplate.fromTemplate(`
  Answer the user's question based only on the following context:
  {context}

  Question: {question}
`);

// Build the chain that will process the request
const chain = RunnableSequence.from([
  {
    context: (input) => retriever.invoke(input.question).then(formatDocumentsAsString),
    question: (input) => input.question,
  },
  prompt,
  model,
  new StringOutputParser(),
]);

// Run the chain with a question
chain.invoke({
  question: "What is the scientific name for a cat?",
}).then((result) => console.log(result)).catch((e) => console.error(e));

// Expected output: Felis catus.
