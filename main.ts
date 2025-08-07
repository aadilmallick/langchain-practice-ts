import { ChatOllama } from "npm:@langchain/ollama";
import { OllamaLangchain } from "./OllamaLangchain.ts";
import { z } from "npm:zod";
import { ChatPromptTemplate } from "npm:@langchain/core/prompts";
import {
  DocumentLoaders,
  OllamaLangchainEmbeddings,
  VectorStoreManager,
} from "./OllamaEmbedding.ts";

const ollamaLangchain = new OllamaLangchain("llama3.2:latest");
const ollamaEmbeddings = new OllamaLangchainEmbeddings("mxbai-embed-large");
const vectorStore = VectorStoreManager.createChroma({
  embeddings: ollamaEmbeddings.embeddings,
  collectionName: "default",
  path: "./chroma",
  numDimensions: 1024,
});

async function exists(filePath: string): Promise<boolean> {
  try {
    const file = await Deno.stat(filePath);
    return file.isFile;
  } catch (error) {
    return false;
  }
}

async function checkFileExists(filePath: string): Promise<boolean> {
  try {
    return await exists(filePath);
  } catch (error) {
    console.error(`Error checking if file exists: ${error}`);
    return false;
  }
}

if (!(await checkFileExists("./chroma"))) {
  const documents = await DocumentLoaders.fromHN(44427757);
  await vectorStore.addDocuments(documents);
  console.log("Documents added to vector store");
} else {
  const similarDocuments = await vectorStore.similaritySearch(
    "prompt engineering vs context engineering",
    {
      topK: 3,
    }
  );
  console.log(similarDocuments);
}

// const newLlm = ollamaLangchain.getLLMWithTools([weatherTool]);

// const response = await newLlm.invoke(
//   "What is the current weather in San Francisco? Use the weather tool to get the weather. Ensure you use the 'get_current_weather' tool."
// );
// console.log(response);

// const structuredOutputLlm = ollamaLangchain.getLLMWithStructuredOutput(
//   z.object({
//     weather: z.string(),
//   })
// );

// const structuredResponse = await structuredOutputLlm.invoke(
//   "What is the current weather in San Francisco? Hint: it's sunny."
// );
// console.log(structuredResponse);

// const chain = ollamaLangchain.createChain([

// const result = await llm.invoke("What is the capital of France?");
// console.log(result);

// // 2. Load the Wikipedia tool
// const wikipedia = new WikipediaQueryRun();
// const tools = [wikipedia];

// // 3. Initialize the agent
// const agent = await initializeAgentExecutorWithOptions(tools, llm, {
//   agentType: "zero-shot-react-description",
//   verbose: true,
// });

// // 4. Get user input and run the agent
// const userPrompt = prompt("The Wikipedia research task: ");
// if (userPrompt) {
//   const result = await agent.run(userPrompt);
//   console.log(result);
// }
