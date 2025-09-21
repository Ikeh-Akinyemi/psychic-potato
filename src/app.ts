import * as dotenv from 'dotenv';
dotenv.config({
  path: ".env.local"
});

// Our knowledge base
const documents = [
  "The cat, a small carnivorous mammal, is often kept as a pet.",
  "The scientific name for the domestic cat is Felis catus.",
  "Cats have excellent night vision, hearing, and a strong sense of smell.",
];

// Pre-compute embeddings for our documents to create our "vector store"
let documentEmbeddings: number[][];

interface DocumentMatch {
  content: string;
  similarity: number;
}

async function main() {
  documentEmbeddings = await Promise.all(documents.map(getEmbedding));

  // --- Main Orchestration ---
  const question = "What is the scientific name for a cat?";

  console.log(`Question: ${question}`);

  // 1. Get the embedding for the user's question
  const queryEmbedding = await getEmbedding(question);

  // 2. Find relevant documents from our vector store
  const similarDocuments = findSimilarDocuments(queryEmbedding);
  const context = similarDocuments.map(doc => doc.content).join("\n");

  console.log(`\nFound Context:\n${context}`);

  // 3. Generate a final answer using the LLM
  const finalAnswer = await getAnswerFromLLM(question, context);

  console.log(`\nFinal Answer:\n${finalAnswer}`);
  // Expected output: Felis catus.
}


// Helper function for vector similarity
function cosineSimilarity(vecA: number[], vecB: number[]): number {
  const dotProduct = vecA.reduce((sum, a, i) => sum + a * vecB[i]!, 0);
  const magnitudeA = Math.sqrt(vecA.reduce((sum, a) => sum + a * a, 0));
  const magnitudeB = Math.sqrt(vecB.reduce((sum, b) => sum + b * b, 0));
  return dotProduct / (magnitudeA * magnitudeB);
}

async function getEmbedding(text: string): Promise<number[]> {
  const response = await fetch("https://api.openai.com/v1/embeddings", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${process.env.OPENAI_API_KEY}`,
    },
    body: JSON.stringify({
      input: text,
      model: "text-embedding-3-small",
    }),
  });

  const { data } = await response.json();
  return data[0].embedding;
}

function findSimilarDocuments(queryEmbedding: number[], topK = 2): DocumentMatch[] {
  const matches = documents.map((doc, i) => ({
    content: doc,
    similarity: cosineSimilarity(queryEmbedding, documentEmbeddings[i]!),
  }));

  return matches.sort((a, b) => b.similarity - a.similarity).slice(0, topK);
}

async function getAnswerFromLLM(question: string, context: string): Promise<string> {
  const response = await fetch("https://api.openai.com/v1/chat/completions", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${process.env.OPENAI_API_KEY}`,
    },
    body: JSON.stringify({
      model: "gpt-4o",
      messages: [
        {
          role: "system",
          content: `Answer the user's question based only on the following context:\n${context}`,
        },
        {
          role: "user",
          content: question,
        },
      ],
    }),
  });

  const { choices } = await response.json();
  return choices[0].message.content;
}

main().then(() => console.log())
  .catch((err) => console.error(err));
