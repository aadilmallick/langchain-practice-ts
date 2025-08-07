import {
  ChatOllama,
  ChatOllamaCallOptions,
  OllamaEmbeddingsCallOptions,
  OllamaEmbeddings,
} from "npm:@langchain/ollama";
import { ChatPromptTemplate } from "npm:@langchain/core/prompts";
import { tool, DynamicStructuredTool } from "npm:@langchain/core/tools";
import { PDFLoader } from "npm:@langchain/community/document_loaders/fs/pdf";
import { Chroma } from "npm:@langchain/community/vectorstores/chroma";
import {
  RecursiveCharacterTextSplitter,
  CharacterTextSplitter,
  MarkdownTextSplitter,
  TextSplitter,
} from "npm:@langchain/textsplitters";
import type { Document } from "npm:@langchain/core/documents";
import type {
  VectorStore,
  SaveableVectorStore,
} from "npm:@langchain/core/vectorstores";
import { CSVLoader } from "npm:@langchain/community/document_loaders/fs/csv";
import {
  PlaywrightWebBaseLoader,
  Page,
  Browser,
} from "npm:@langchain/community/document_loaders/web/playwright";
import {
  DocumentLoader,
  BaseDocumentLoader,
} from "npm:@langchain/core/document_loaders/base";
import { HNLoader } from "npm:@langchain/community/document_loaders/web/hn";

export class DocumentLoaders {
  static async fromPDF(pdf: string | Blob, splitter?: TextSplitter) {
    const loader = new PDFLoader(pdf);
    const docs = await loader.load();
    const finalSplitter =
      splitter ??
      new RecursiveCharacterTextSplitter({
        chunkSize: 1000,
        chunkOverlap: 200,
      });
    const splitDocs = await finalSplitter.splitDocuments(docs);
    return splitDocs;
  }

  static async fromCSV(csv: string | Blob, splitter?: TextSplitter) {
    const loader = new CSVLoader(csv);
    const docs = await loader.load();
    const finalSplitter =
      splitter ??
      new RecursiveCharacterTextSplitter({
        chunkSize: 1000,
        chunkOverlap: 200,
      });
    const splitDocs = await finalSplitter.splitDocuments(docs);
    return splitDocs;
  }

  static async fromWeb(url: string, splitter?: TextSplitter) {
    const loader = new PlaywrightWebBaseLoader(url, {
      launchOptions: {
        headless: true,
        args: ["--no-sandbox", "--disable-setuid-sandbox"],
      },
      gotoOptions: {
        waitUntil: "domcontentloaded",
      },
    });
    const docs = await loader.load();
    const finalSplitter =
      splitter ??
      new RecursiveCharacterTextSplitter({
        chunkSize: 1000,
        chunkOverlap: 200,
      });
    const splitDocs = await finalSplitter.splitDocuments(docs);
    return splitDocs;
  }

  static async fromHN(hnId: number, splitter?: TextSplitter) {
    const loader = new HNLoader(`https://news.ycombinator.com/item?id=${hnId}`);
    const docs = await loader.load();
    const finalSplitter =
      splitter ??
      new RecursiveCharacterTextSplitter({
        chunkSize: 1000,
        chunkOverlap: 200,
      });
    const splitDocs = await finalSplitter.splitDocuments(docs);
    return splitDocs;
  }
}

export class VectorStoreManager {
  constructor(
    public vectorStore: Chroma,
    public embeddings: OllamaEmbeddings
  ) {}

  static createChroma({
    embeddings,
    collectionName,
    path,
    numDimensions = 1536,
  }: {
    embeddings: OllamaEmbeddings;
    collectionName: string;
    path: string;
    numDimensions?: number;
  }) {
    const vectorStore = new Chroma(embeddings, {
      collectionName: collectionName,
      url: "http://localhost:8000",
      numDimensions,
    });
    return new VectorStoreManager(vectorStore, embeddings);
  }

  async addDocuments(documents: Document[]) {
    await this.vectorStore.addDocuments(documents);
  }

  async similaritySearch(
    query: string,
    options?: {
      topK?: number;
      filter?: (doc: Document) => boolean;
    }
  ) {
    const { topK, filter } = options ?? {
      topK: 10,
      filter: () => true,
    };
    return await this.vectorStore.similaritySearch(query, topK, filter);
  }

  async similaritySearchWithScore(
    query: string,
    options?: {
      topK?: number;
      filter?: (doc: Document) => boolean;
    }
  ) {
    const { topK, filter } = options ?? {
      topK: 10,
      filter: () => true,
    };
    return await this.vectorStore.similaritySearchWithScore(
      query,
      topK,
      filter
    );
  }
}

export class OllamaLangchainEmbeddings {
  public embeddings: OllamaEmbeddings;

  constructor(model: string) {
    this.embeddings = new OllamaEmbeddings({
      baseUrl: "http://localhost:11434",
      model: model,
      maxRetries: 0,
    });
  }
}
