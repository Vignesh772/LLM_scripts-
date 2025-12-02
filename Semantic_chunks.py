import os
from tree_sitter_languages import get_parser
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = "gpt-4o"

# Config
MAX_CHUNK_SIZE = 2500  # characters per semantic chunk


EXT_TO_LANG = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".go": "go",
    ".php": "php",
    ".rb": "ruby",
    ".rs": "rust",
}

LANG_NODES = {
    "python": {
        "class": "class_definition",
        "function": "function_definition",
        "identifier": "identifier",
        "block": "block",
    },
    "javascript": {
        "class": "class_declaration",
        "function": "function_declaration",
        "identifier": "identifier",
        "block": "statement_block",
    },
    "typescript": {
        "class": "class_declaration",
        "function": "function_declaration",
        "identifier": "identifier",
        "block": "statement_block",
    },
    "java": {
        "class": "class_declaration",
        "function": "method_declaration",
        "identifier": "identifier",
        "block": "block",
    },
    "cpp": {
        "class": "class_specifier",
        "function": "function_definition",
        "identifier": "identifier",
        "block": "compound_statement",
    },
    "go": {
        "class": None,
        "function": "function_declaration",
        "identifier": "identifier",
        "block": "block",
    },
    "php": {
        "class": "class_declaration",
        "function": "function_definition",
        "identifier": "name",
        "block": "compound_statement",
    },
    "ruby": {
        "class": "class",
        "function": "method",
        "identifier": "identifier",
        "block": "body_statement",
    },
    "rust": {
        "class": "struct_item",
        "function": "function_item",
        "identifier": "identifier",
        "block": "block",
    },
}


# ------------------------------
# UTILITIES
# ------------------------------
def load_parser(path):
    ext = os.path.splitext(path)[1].lower()
    if ext not in EXT_TO_LANG:
        raise ValueError(f"Unsupported file type: {ext}")
    lang = EXT_TO_LANG[ext]
    return get_parser(lang), lang


def node_text(node, src):
    return src[node.start_byte:node.end_byte].decode()


def split_into_chunks(text, max_size=MAX_CHUNK_SIZE):
    """Split long text blocks into manageable semantic chunks."""
    chunks = []
    while len(text) > max_size:
        split_pos = text.rfind("\n", 0, max_size)
        if split_pos == -1:
            split_pos = max_size
        chunks.append(text[:split_pos])
        text = text[split_pos:]
    if text.strip():
        chunks.append(text)
    return chunks


# ------------------------------
# SEMANTIC CHUNK EXTRACTION
# ------------------------------
def extract_semantic_chunks(tree, source, language):
    nodes = LANG_NODES[language]
    src = source.encode()

    chunks = []

    def add_chunk(title, node):
        text = node_text(node, src).strip()
        if not text:
            return
        for c in split_into_chunks(text):
            chunks.append({"title": title, "text": c})

    def visit(node):
        t = node.type

        # Class-level chunk
        if nodes["class"] and t == nodes["class"]:
            add_chunk("Class", node)

        # Function-level chunk
        if t == nodes["function"]:
            add_chunk("Function", node)

        # Top-level code blocks (initializers, script code, etc.)
        if t in ("expression_statement", "lexical_declaration", "import_statement", "call_expression"):
            add_chunk("Loose Code Block", node)

        for c in node.children:
            visit(c)

    visit(tree.root_node)
    return chunks


# ------------------------------
# LLM Summaries
# ------------------------------
def ask(prompt, text):
    r = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": text},
        ]
    )
    return r.choices[0].message.content.strip()


def summarize_chunk(chunk):
    return ask("Summarize this semantic chunk of code.", chunk["text"])


def summarize_file(chunks):
    titles = [c["title"] for c in chunks]
    return ask("Provide a high-level summary of the file structure.", "\n".join(titles))


# ------------------------------
# MAIN
# ------------------------------
def summarize_source_file(path):
    with open(path, "r", encoding="utf8") as f:
        source = f.read()

    parser, lang = load_parser(path)
    tree = parser.parse(source.encode())

    # Extract semantic chunks
    semantic_chunks = extract_semantic_chunks(tree, source, lang)

    # Summaries
    chunk_summaries = []
    for c in semantic_chunks:
        csum = summarize_chunk(c)
        chunk_summaries.append((c["title"], csum))

    file_summary = summarize_file(semantic_chunks)

    # Output
    out_path = path + "_SUMMARY.md"
    with open(out_path, "w", encoding="utf8") as f:
        f.write("# File Summary\n\n")
        f.write(file_summary + "\n\n")

        f.write("## Chunk Summaries\n")
        for title, summary in chunk_summaries:
            f.write(f"### {title}\n{summary}\n\n")

    print("Saved summary →", out_path)


if __name__ == "__main__":
    summarize_source_file(input("Enter file path: ").strip())
