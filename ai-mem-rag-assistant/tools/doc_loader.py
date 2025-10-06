from langchain.document_loaders import (
    TextLoader,
    UnstructuredFileLoader,
    PyPDFLoader,
)
from langchain.schema import Document
import os
import tempfile

from tools.screenplay_parser import load_screenplay_documents


SCREENPLAY_EXTENSIONS = {".fountain", ".fdx"}


def load_documents(file_path=None, text=None, document_type: str = "auto"):
    if file_path:
        # Check if the file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The file {file_path} does not exist.")

        # Get the file extension
        _, file_extension = os.path.splitext(file_path)

        # Attempt screenplay-aware parsing when requested or when extension matches
        screenplay_requested = document_type == "screenplay"
        if screenplay_requested or file_extension.lower() in SCREENPLAY_EXTENSIONS:
            try:
                return load_screenplay_documents(file_path)
            except Exception as e:  # noqa: BLE001
                print(
                    "Falling back to default loader after screenplay parse error:",
                    str(e),
                )

        # Choose the appropriate loader based on the file extension
        if file_extension.lower() == ".txt":
            loader = TextLoader(file_path)
        elif file_extension.lower() == ".pdf":
            loader = PyPDFLoader(file_path)
        else:
            # Use UnstructuredFileLoader for other file types
            loader = UnstructuredFileLoader(file_path)

        try:
            documents = loader.load()
            return documents
        except Exception as e:
            print(f"Error loading document: {str(e)}")
            return None

    elif text:
        if document_type == "screenplay":
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    "w", suffix=".fountain", delete=False
                ) as temp_file:
                    temp_file.write(text)
                    temp_path = temp_file.name
                documents = load_screenplay_documents(temp_path)
                return documents
            except Exception as e:  # noqa: BLE001
                print(
                    "Falling back to basic text document after screenplay parse error:",
                    str(e),
                )
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)
        # If text is provided directly, create a Document object
        try:
            return [Document(page_content=text, metadata={"source": "user_input"})]
        except Exception as e:
            print(f"Error creating document from text: {str(e)}")
            return None
    else:
        return None
