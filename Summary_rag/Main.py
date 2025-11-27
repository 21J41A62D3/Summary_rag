import warnings
warnings.filterwarnings("ignore")

import wget
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain_community.llms import HuggingFacePipeline

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# ----------------------
# Download Document
# ----------------------
filename = "companyPolicies.txt"
url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/6JDbUb_L3egv_eOkouY71A.txt"
wget.download(url, out=filename)
print("\n✅ File downloaded!")

# ----------------------
# Load and Split Document
# ----------------------
loader = TextLoader(filename)
documents = loader.load()

text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
texts = text_splitter.split_documents(documents)
print(f"✅ Total Chunks Prepared: {len(texts)}")

# ----------------------
# Create Vector Store
# ----------------------
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
docsearch = Chroma.from_documents(texts, embeddings)
print("✅ Document embedded into ChromaDB")

# ----------------------
# Local HuggingFace LLM
# ----------------------
model_name = "distilbert/distilgpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

text_gen = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=200,
    temperature=0.2,
)

hf_llm = HuggingFacePipeline(pipeline=text_gen)
print("✅ Local HuggingFace Model Loaded")

# ----------------------
# Custom Prompt for RAG Answers
# ----------------------
prompt_template = """
Answer using ONLY the context below.

Context:
{context}

Question: {question}

If the answer is not in the context, respond:
"I don't know based on the document."
"""

PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=prompt_template
)

# ----------------------
# Conversational Retrieval
# ----------------------
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

qa_chain = ConversationalRetrievalChain.from_llm(
    llm=hf_llm,
    retriever=docsearch.as_retriever(),
    memory=memory,
    combine_docs_chain_kwargs={"prompt": PROMPT},
    return_source_documents=False
)

# ----------------------
# Chat Loop
# ----------------------
def qa_chat():
    print("\n💬 Ask me aboutCompany Policies! (Type exit to quit)\n")
    while True:
        query = input("You: ")

        if query.lower() in ["exit", "quit", "bye"]:
            print("Bot: Goodbye! 👋")
            break

        response = qa_chain.invoke({"question": query})
        print("Bot:", response["answer"])

if __name__ == "__main__":
    qa_chat()
