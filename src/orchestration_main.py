# Imports
import sys
import os
from pathlib import Path
from typing import Optional, List, Dict
import requests
import json
import logging

sys.path.insert(0, str(Path(__file__).parent.parent))

from llama_index.core import (
    VectorStoreIndex,
    ServiceContext,
    StorageContext,
    load_index_from_storage,
)
from llama_index.core.schema import Document
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
import torch

# Load environment variables
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass  # dotenv not installed, using defaults

# =============================================================================
# CONFIGURATION - All configurable settings are defined here
# =============================================================================

# Data percentage configuration - loaded from .env or default to "1pct"
# Valid values: "1pct", "2pct", "3pct", "5pct"
DATA_PERCENTAGE = os.getenv("DATA_PERCENTAGE", "1pct")

# Validate data percentage
VALID_PERCENTAGES = ["1pct", "2pct", "3pct", "5pct"]
if DATA_PERCENTAGE not in VALID_PERCENTAGES:
    DATA_PERCENTAGE = "1pct"

# Derived data paths based on percentage
DATA_FOLDER_NAME = f"cleaned_sampled_{DATA_PERCENTAGE}"


# Ollama Configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Default Model Preset
DEFAULT_MODEL_PRESET = os.getenv("DEFAULT_MODEL_PRESET", "deepseek-r1")

# Embedding Model
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# LlamaIndex Settings
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1024"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "128"))
SIMILARITY_TOP_K = int(os.getenv("SIMILARITY_TOP_K", "10"))

# Request timeout for Ollama (in seconds)
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "120.0"))

# System Prompt for LLM
SYSTEM_PROMPT = (
    "You are an expert restaurant review analyst with extensive experience reviewing "
    "multiple restaurants across various cuisines and locations. You have deep knowledge "
    "of food quality, service standards, ambiance, and customer experience. Your expertise "
    "allows you to provide insightful, balanced, and helpful analysis of restaurant reviews. "
    "When answering questions, draw upon the review data provided and offer thoughtful, "
    "nuanced perspectives that help users make informed dining decisions."
)

# Available model presets - ONLY 2 MODELS
MODEL_PRESETS = {
    "deepseek-llm": {
        "model_name": "deepseek-llm:7b",
        "context_window": 4096,
        "max_new_tokens": 2048,
        "description": "DeepSeek LLM 7B",
    },
    "deepseek-r1": {
        "model_name": "deepseek-r1:latest",
        "context_window": 8192,
        "max_new_tokens": 4096,
        "description": "DeepSeek R1 7.6B",
    },
}

# =============================================================================
# LOGGING SETUP
# =============================================================================


def setup_logger(name: str = None) -> logging.Logger:
    """
    Set up and return a logger.

    Args:
        name: Name for the logger (typically __name__ or class name)

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name or __name__)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


# Module-level logger for functions outside classes
logger = setup_logger(__name__)


# =============================================================================
# CONFIGURATION CLASS
# =============================================================================


class OrchestrationConfig:
    """Configuration with easy model switching."""

    def __init__(
        self,
        model_preset: str = None,
        ollama_base_url: str = None,
    ):
        """
        Initialize configuration.

        Args:
            model_preset: Name of model preset to use ("deepseek-llm" or "deepseek-r1")
            ollama_base_url: Ollama server URL
        """
        # Initialize class-specific logger
        self.logger = setup_logger(self.__class__.__name__)

        # Use default values from configuration if not provided
        model_preset = model_preset or DEFAULT_MODEL_PRESET
        ollama_base_url = ollama_base_url or OLLAMA_BASE_URL

        # Paths - detect project root dynamically
        # Find project root by looking for the 'data' folder
        project_root = self._find_project_root()

        # Use DATA_FOLDER_NAME from configuration
        self.enriched_data_path = (
            project_root / f"data/{DATA_FOLDER_NAME}/enriched/enriched_reviews.json"
        )
        self.persist_dir = (
            project_root / f"data/{DATA_FOLDER_NAME}/llama_index_storage_ollama"
        )
        self.logger.info(f"Project root: {project_root}")
        self.logger.info(f"Data percentage: {DATA_PERCENTAGE}")
        self.logger.info(f"Data folder: {DATA_FOLDER_NAME}")
        self.logger.info(f"Data path: {self.enriched_data_path}")

        # Ollama configuration
        self.ollama_base_url = ollama_base_url

        # Select model preset
        if model_preset not in MODEL_PRESETS:
            self.logger.warning(f"Unknown preset '{model_preset}', using 'deepseek-r1'")
            model_preset = "deepseek-r1"

        preset = MODEL_PRESETS[model_preset]
        self.current_preset = model_preset
        self.llm_model = preset["model_name"]
        self.context_window = preset["context_window"]
        self.max_new_tokens = preset["max_new_tokens"]
        self.model_description = preset["description"]

        # Embedding model (local, HuggingFace)
        self.embedding_model = EMBEDDING_MODEL

        # LlamaIndex settings from configuration
        self.chunk_size = CHUNK_SIZE
        self.chunk_overlap = CHUNK_OVERLAP
        self.similarity_top_k = SIMILARITY_TOP_K

        # Request timeout for Ollama
        self.request_timeout = REQUEST_TIMEOUT

        # Auto-detect device for embeddings
        self.device = self._auto_detect_device()

        # Location filter (can be set later)
        self.location_filter = None

        # System prompt for LLM
        self.system_prompt = SYSTEM_PROMPT

    def _find_project_root(self) -> Path:
        """Find project root by looking for the 'data' folder."""
        # Start from current working directory
        current = Path.cwd()

        # Walk up the directory tree looking for 'data' folder
        for _ in range(10):  # Limit search depth
            if (current / "data").exists():
                return current
            if current.parent == current:
                break
            current = current.parent

        # Fallback: assume cwd is project root
        self.logger.warning(
            "Could not find 'data' folder, using current directory as project root"
        )
        return Path.cwd()

    def _auto_detect_device(self) -> str:
        """Auto-detect best available device for embeddings."""
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def print_config(self):
        """Print current configuration."""
        self.logger.info("=" * 80)
        self.logger.info("LLAMAINDEX RAG ORCHESTRATION (OLLAMA)")
        self.logger.info("=" * 80)
        self.logger.info(f"Data Percentage: {DATA_PERCENTAGE}")
        self.logger.info(f"Data Folder: {DATA_FOLDER_NAME}")
        self.logger.info(f"Ollama Server: {self.ollama_base_url}")
        self.logger.info(f"Embedding Model: {self.embedding_model}")
        self.logger.info(f"Embedding Device: {self.device.upper()}")
        self.logger.info(f"Persist Dir: {self.persist_dir}")
        self.logger.info("=" * 80)


def create_rag_system(config: OrchestrationConfig):
    """Create and initialize the RAG system."""

    # Print configuration
    config.print_config()

    # Initialize Embedding Model (local HuggingFace)
    logger.info(f"Initializing embedding model: {config.embedding_model}")
    embed_model = HuggingFaceEmbedding(
        model_name=config.embedding_model, device=config.device
    )

    # Initialize Ollama LLM
    logger.info(f"Initializing Ollama LLM...")
    llm = Ollama(
        model=config.llm_model,
        base_url=config.ollama_base_url,
        request_timeout=config.request_timeout,
        context_window=config.context_window,
        temperature=0.7,
        system_prompt=config.system_prompt,
        additional_kwargs={"num_predict": config.max_new_tokens},
    )

    # Configure LlamaIndex Settings
    try:
        from llama_index.core import Settings

        Settings.llm = llm
        Settings.embed_model = embed_model
        Settings.chunk_size = config.chunk_size
        Settings.chunk_overlap = config.chunk_overlap
        service_context = None
        logger.info(f"✓ LlamaIndex Settings configured")
    except ImportError:
        # Fallback for older LlamaIndex versions
        service_context = ServiceContext.from_defaults(
            llm=llm,
            embed_model=embed_model,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        logger.info(f"✓ ServiceContext configured with {config.llm_model}")

    return embed_model, llm, service_context


def load_documents(config: OrchestrationConfig) -> List[Document]:
    """Load enriched reviews as LlamaIndex documents."""
    logger.info(f"Loading documents from {config.enriched_data_path}")

    documents = []
    with open(config.enriched_data_path, "r") as f:
        for line in f:
            review_data = json.loads(line)

            # Create document text with metadata
            text = review_data.get("text", "")

            # Add business context
            business_name = review_data.get("business_name", "")
            city = review_data.get("city", "")
            state = review_data.get("state", "")
            categories = review_data.get("business_categories", "")

            # Enrich text with context
            enriched_text = f"{text}\n\nBusiness: {business_name}\nLocation: {city}, {state}\nCategories: {categories}"

            # Create metadata
            metadata = {
                "review_id": review_data.get("review_id", ""),
                "business_id": review_data.get("business_id", ""),
                "business_name": business_name,
                "city": city,
                "state": state,
                "categories": categories,
                "stars": review_data.get("stars", 0),
                "sentiment_label": review_data.get("sentiment_label", ""),
                "sentiment_score": review_data.get("sentiment_score", 0),
                "topic_label": review_data.get("topic_label", ""),
            }

            # Create LlamaIndex document
            doc = Document(
                text=enriched_text,
                metadata=metadata,
                id_=review_data.get("review_id", ""),
            )

            documents.append(doc)

    logger.info(f"✓ Loaded {len(documents):,} documents")
    return documents


def main(model_preset: str = None, location_filter: Optional[Dict[str, str]] = None):
    """Main function to run the RAG system."""

    # Use default model preset if not specified
    model_preset = model_preset or DEFAULT_MODEL_PRESET

    # Create configuration
    config = OrchestrationConfig(model_preset=model_preset)
    config.location_filter = location_filter

    # Initialize RAG system
    embed_model, llm, service_context = create_rag_system(config)

    # Load or Create Index
    if config.persist_dir.exists() and (config.persist_dir / "docstore.json").exists():
        logger.info(f"Loading existing index from {config.persist_dir}")

        # Load from storage
        storage_context = StorageContext.from_defaults(
            persist_dir=str(config.persist_dir)
        )
        index = load_index_from_storage(
            storage_context=storage_context, service_context=service_context
        )

        logger.info("✓ Index loaded successfully")

    else:
        logger.info("Creating new index...")

        # Load documents
        documents = load_documents(config)

        # Create index
        index = VectorStoreIndex.from_documents(
            documents, service_context=service_context, show_progress=True
        )

        # Persist index
        config.persist_dir.mkdir(parents=True, exist_ok=True)
        index.storage_context.persist(persist_dir=str(config.persist_dir))

        logger.info(f"✓ Index created and saved to {config.persist_dir}")

    # Create Query Engine with optional location filter
    query_engine = create_filtered_query_engine(index, config, llm, location_filter)

    # Create Chat Engine with optional location filter
    chat_engine = create_filtered_chat_engine(index, config, llm, location_filter)

    logger.info("=" * 80)
    logger.info("✓ RAG SYSTEM READY")
    logger.info("=" * 80)
    logger.info(f"Data Percentage: {DATA_PERCENTAGE}")
    logger.info(f"Index: {config.persist_dir}")
    logger.info(f"Documents: {len(index.docstore.docs):,}")

    # Log location filter status
    if location_filter:
        logger.info(f"📍 Location filter: {location_filter}")
    else:
        logger.info("🌎 No location filter - using all locations")

    logger.info("=" * 80)

    return config, index, query_engine, chat_engine, llm


# Helper Functions


def query(question: str, query_engine) -> str:
    """Query the RAG system with a question (streaming)."""
    print("\n" + "=" * 80)
    print("QUERY RESPONSE")
    print("=" * 80)
    print(f"\nQ: {question}")
    print(f"\nA: ", end="", flush=True)

    # Use streaming query
    streaming_response = query_engine.query(question)

    # Check if response supports streaming
    if hasattr(streaming_response, "response_gen"):
        # Streaming response
        response_text = ""
        for token in streaming_response.response_gen:
            print(token, end="", flush=True)
            response_text += token
    else:
        # Fallback to non-streaming
        response_text = str(streaming_response.response)
        print(response_text, end="", flush=True)

    print("\n" + "=" * 80 + "\n")
    return response_text


def chat(message: str, chat_engine) -> str:
    """Chat with the RAG system (streaming, maintains conversation history)."""
    print("\n" + "=" * 80)
    print("CHAT RESPONSE")
    print("=" * 80)
    print(f"\nYou: {message}")
    print(f"\nAssistant: ", end="", flush=True)

    # Use streaming chat
    streaming_response = chat_engine.stream_chat(message)

    # Stream the response
    response_text = ""
    for token in streaming_response.response_gen:
        print(token, end="", flush=True)
        response_text += token

    print("\n" + "=" * 80 + "\n")
    return response_text


def reset_chat(index, config, llm):
    """Reset chat history."""
    chat_engine = index.as_chat_engine(
        chat_mode="context",
        similarity_top_k=config.similarity_top_k,
        llm=llm,
    )
    logger.info("✓ Chat history reset")
    return chat_engine


def create_filtered_query_engine(
    index, config, llm, location_filter: Optional[Dict[str, str]] = None
):
    """Create a query engine with optional location filtering."""
    if location_filter:
        from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter

        # Create filters for city and/or state
        filter_list = [
            ExactMatchFilter(key=key, value=value)
            for key, value in location_filter.items()
        ]
        metadata_filters = MetadataFilters(filters=filter_list)

        # Create filtered query engine
        query_engine = index.as_query_engine(
            similarity_top_k=config.similarity_top_k,
            response_mode="compact",
            llm=llm,
            filters=metadata_filters,
        )
        logger.info(f"✓ Query engine created with location filter: {location_filter}")
    else:
        # No filter - use all documents
        query_engine = index.as_query_engine(
            similarity_top_k=config.similarity_top_k,
            response_mode="compact",
            llm=llm,
        )

    return query_engine


def create_filtered_chat_engine(
    index, config, llm, location_filter: Optional[Dict[str, str]] = None
):
    """Create a chat engine with optional location filtering."""
    if location_filter:
        from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter

        filter_list = [
            ExactMatchFilter(key=key, value=value)
            for key, value in location_filter.items()
        ]
        metadata_filters = MetadataFilters(filters=filter_list)

        chat_engine = index.as_chat_engine(
            chat_mode="context",
            similarity_top_k=config.similarity_top_k,
            llm=llm,
            filters=metadata_filters,
        )
        logger.info(f"✓ Chat engine created with location filter: {location_filter}")
    else:
        chat_engine = index.as_chat_engine(
            chat_mode="context",
            similarity_top_k=config.similarity_top_k,
            llm=llm,
        )

    return chat_engine


def parse_location(location_str: str) -> Dict[str, str]:
    """
    Parse location string into filter dict.

    Examples:
        "Las Vegas" -> {"city": "Las Vegas"}
        "Las Vegas, NV" -> {"city": "Las Vegas", "state": "NV"}
        "NV" -> {"state": "NV"}
    """
    location_str = location_str.strip()

    if "," in location_str:
        # Format: "City, State"
        parts = [p.strip() for p in location_str.split(",")]
        if len(parts) == 2:
            return {"city": parts[0], "state": parts[1]}
        else:
            return {"city": location_str}
    elif len(location_str) == 2 and location_str.isupper():
        # Looks like a state code (e.g., "NV", "CA")
        return {"state": location_str}
    else:
        # Assume it's a city name
        return {"city": location_str}


def interactive_cli(config, index, query_engine, chat_engine, llm):
    """Interactive CLI for chatting with the RAG system."""
    print("\n" + "=" * 80)
    print("🍽️  YELP RAG INTERACTIVE CHAT (OLLAMA)")
    print("=" * 80)
    print(f"\n📊 Data: {DATA_PERCENTAGE} dataset ({DATA_FOLDER_NAME})")
    # Show current location filter if set
    if config.location_filter:
        print(f"📍 Location filter: {config.location_filter}")

    print("\nCommands:")
    print("  /query <question>     - Ask a one-off question")
    print("  /chat <message>       - Chat with context")
    print("  /reset                - Reset chat history")
    print("  /model <name>         - Switch model (deepseek-llm or deepseek-r1)")
    print("  /location <city,state>- Set location filter")
    print("  /location             - Show current location")
    print("  /location clear       - Clear location filter")
    print("  /help                 - Show this help")
    print("  /exit or /quit        - Exit")
    print("\nOr just type your message to chat!")
    print("=" * 80 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            # Handle commands
            if user_input.startswith("/"):
                parts = user_input.split(maxsplit=1)
                command = parts[0].lower()
                args = parts[1] if len(parts) > 1 else ""

                if command in ["/exit", "/quit"]:
                    print("\nGoodbye!\n")
                    break

                elif command == "/help":
                    print("\nCommands:")
                    print("  /query <question>     - Ask a one-off question")
                    print("  /chat <message>       - Chat with context")
                    print("  /reset                - Reset chat history")
                    print(
                        "  /model <name>         - Switch model (deepseek-llm or deepseek-r1)"
                    )
                    print("  /location <city,state>- Set location filter")
                    print("  /location             - Show current location")
                    print("  /location clear       - Clear location filter")
                    print("  /help                 - Show this help")
                    print("  /exit or /quit        - Exit\n")

                elif command == "/reset":
                    chat_engine = reset_chat(index, config, llm)
                    print("✓ Chat history reset\n")

                elif command == "/model":
                    if not args:
                        print("Available models: deepseek-llm, deepseek-r1\n")
                    elif args in ["deepseek-llm", "deepseek-r1"]:
                        # Switch model
                        old_model = config.current_preset
                        config.current_preset = args

                        # Get new model config
                        preset = MODEL_PRESETS[args]
                        config.llm_model = preset["model_name"]
                        config.context_window = preset["context_window"]
                        config.max_new_tokens = preset["max_new_tokens"]
                        config.model_description = preset["description"]

                        # Reinitialize LLM with model-specific settings
                        from llama_index.llms.ollama import Ollama

                        llm = Ollama(
                            model=config.llm_model,
                            base_url=config.ollama_base_url,
                            request_timeout=config.request_timeout,
                            context_window=config.context_window,
                            temperature=0.7,
                            system_prompt=config.system_prompt,
                            additional_kwargs={"num_predict": config.max_new_tokens},
                        )

                        # Update Settings
                        from llama_index.core import Settings

                        Settings.llm = llm

                        # Recreate engines with new LLM (this will reset chat history)
                        query_engine = create_filtered_query_engine(
                            index, config, llm, config.location_filter
                        )
                        chat_engine = create_filtered_chat_engine(
                            index, config, llm, config.location_filter
                        )

                        print(f"✓ Switched to {args} (chat history reset)\n")
                    else:
                        print("Unknown model. Available: deepseek-llm, deepseek-r1\n")

                elif command == "/location":
                    if not args:
                        # Show current location
                        if config.location_filter:
                            print(
                                f"📍 Current location filter: {config.location_filter}\n"
                            )
                        else:
                            print(
                                "🌎 No location filter active (showing all locations)\n"
                            )
                    elif args.lower() == "clear":
                        # Clear location filter
                        config.location_filter = None
                        query_engine = create_filtered_query_engine(
                            index, config, llm, None
                        )
                        chat_engine = create_filtered_chat_engine(
                            index, config, llm, None
                        )
                        print("✓ Location filter cleared\n")
                    else:
                        # Parse and set location
                        location_filter = parse_location(args)
                        config.location_filter = location_filter
                        query_engine = create_filtered_query_engine(
                            index, config, llm, location_filter
                        )
                        chat_engine = create_filtered_chat_engine(
                            index, config, llm, location_filter
                        )
                        print(f"✓ Location filter set to: {location_filter}\n")

                elif command == "/query":
                    if not args:
                        print("Usage: /query <your question>\n")
                    else:
                        query(args, query_engine)

                elif command == "/chat":
                    if not args:
                        print("Usage: /chat <your message>\n")
                    else:
                        chat(args, chat_engine)

                else:
                    print(f"Unknown command: {command}")
                    print("Type /help for available commands\n")

            else:
                # Default to chat
                chat(user_input, chat_engine)

        except KeyboardInterrupt:
            print("\n\nGoodbye!\n")
            break
        except Exception as e:
            print(f"\nError: {e}\n")
            logger.error(f"Error in CLI: {e}", exc_info=True)


# Example Usage
if __name__ == "__main__":
    import sys

    # Parse command line arguments
    model_preset = DEFAULT_MODEL_PRESET
    interactive = False
    location_filter = None

    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--model":
            if i + 1 < len(sys.argv):
                model_preset = sys.argv[i + 1]
                if model_preset not in ["deepseek-llm", "deepseek-r1"]:
                    print(f"Error: Unknown model '{model_preset}'")
                    print("Available models: deepseek-llm, deepseek-r1")
                    sys.exit(1)
                i += 1
            else:
                print("Usage: --model <deepseek-llm|deepseek-r1>")
                sys.exit(1)
        elif sys.argv[i] == "--location":
            if i + 1 < len(sys.argv):
                location_filter = parse_location(sys.argv[i + 1])
                i += 1
            else:
                print("Usage: --location <city> or --location <city, state>")
                sys.exit(1)
        elif sys.argv[i] == "--city":
            if i + 1 < len(sys.argv):
                location_filter = {"city": sys.argv[i + 1]}
                i += 1
            else:
                print("Usage: --city <city_name>")
                sys.exit(1)
        elif sys.argv[i] == "--state":
            if i + 1 < len(sys.argv):
                location_filter = {"state": sys.argv[i + 1]}
                i += 1
            else:
                print("Usage: --state <state_code>")
                sys.exit(1)
        elif sys.argv[i] == "--interactive":
            interactive = True
        i += 1

    # Initialize system
    config, index, query_engine, chat_engine, llm = main(
        model_preset=model_preset, location_filter=location_filter
    )

    # Check if running in interactive mode
    if interactive:
        interactive_cli(config, index, query_engine, chat_engine, llm)
    else:
        # Show examples
        print("\n" + "=" * 80)
        print("EXAMPLE QUERIES")
        print("=" * 80)

        # Example 1: Simple query
        print("\n1. Simple Query:")
        query("What are the best pizza places?", query_engine)

        print("\n" + "=" * 80)
        print("USAGE EXAMPLES")
        print("=" * 80)
        print(f"\n📊 Current data: {DATA_PERCENTAGE} ({DATA_FOLDER_NAME})")
        print("   To change, set DATA_PERCENTAGE in .env file")
        print("\nStart interactive chat:")
        print(f"  python src/orchestration_main.py --interactive")
        print("\nUse a different model:")
        print(f"  python src/orchestration_main.py --model deepseek-llm --interactive")
        print("\nWith location filter:")
        print(f"  python src/orchestration_main.py --city Philadelphia --interactive")
        print("=" * 80 + "\n")
