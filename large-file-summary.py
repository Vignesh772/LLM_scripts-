import os
from tree_sitter_languages import get_parser
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = "gpt-4o"


# -------------------------------------------------
# Load language-appropriate parser
# -------------------------------------------------
def load_parser_for_file(filepath):
    ext = os.path.splitext(filepath)[1].lower()

    mapping = {
        ".py": "python",
        ".js": "javascript",
        ".ts": "typescript",
        ".java": "java",
        ".c": "c",
        ".h": "c",
        ".cpp": "cpp",
        ".hpp": "cpp",
        ".cc": "cpp",
        ".go": "go",
        ".php": "php",
        ".rb": "ruby",
        ".rs": "rust",
    }

    if ext not in mapping:
        raise ValueError(f"No parser available for extension {ext}")

    language = mapping[ext]
    parser = get_parser(language)
    return parser, language


# -------------------------------------------------
# Extract functions/classes in a LANGUAGE-AWARE way
# -------------------------------------------------
LANGUAGE_NODES = {
    "python": {
        "class": "class_definition",
        "function": "function_definition",
        "identifier": "identifier",
        "body": "block",
    },
    "javascript": {
        "class": "class_declaration",
        "function": "function_declaration",
        "identifier": "identifier",
        "body": "statement_block",
    },
    "typescript": {
        "class": "class_declaration",
        "function": "function_declaration",
        "identifier": "identifier",
        "body": "statement_block",
    },
    "java": {
        "class": "class_declaration",
        "function": "method_declaration",
        "identifier": "identifier",
        "body": "block",
    },
    "cpp": {
        "class": "class_specifier",
        "function": "function_definition",
        "identifier": "identifier",
        "body": "compound_statement",
    },
    "go": {
        "class": None,  # Go has no classes
        "function": "function_declaration",
        "identifier": "identifier",
        "body": "block",
    },
    "php": {
        "class": "class_declaration",
        "function": "function_definition",
        "identifier": "name",
        "body": "compound_statement",
    },
    "ruby": {
        "class": "class",
        "function": "method",
        "identifier": "identifier",
        "body": "body_statement",
    },
    "rust": {
        "class": "struct_item",
        "function": "function_item",
        "identifier": "identifier",
        "body": "block",
    },
}


def node_text(node, source_bytes):
    return source_bytes[node.start_byte:node.end_byte].decode()


def extract_symbols(tree, language, source):
    config = LANGUAGE_NODES[language]
    src = source.encode()

    class_nodes = []
    function_nodes = []

    cursor = tree.walk()

    def visit(node):
        t = node.type

        # ---- CLASSES ----
        if config["class"] and t == config["class"]:
            name = None
            for c in node.children:
                if c.type == config["identifier"]:
                    name = node_text(c, src)
                    break
            class_nodes.append({"name": name, "source": node_text(node, src)})

        # ---- FUNCTIONS / METHODS ----
        if t == config["function"]:
            name = None
            for c in node.children:
                if c.type == config["identifier"]:
                    name = node_text(c, src)
                    break
            function_nodes.append({"name": name, "source": node_text(node, src)})

        for c in node.children:
            visit(c)

    visit(tree.root_node)
    return class_nodes, function_nodes


# -------------------------------------------------
# LLM Summaries
# -------------------------------------------------
def ask_llm(prompt, text):
    res = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": text},
        ]
    )
    return res.choices[0].message.content.strip()


def summarize_class(cls):
    return ask_llm(
        "Summarize this class with purpose, attributes, behavior, interactions.",
        cls["source"]
    )


def summarize_function(fn):
    return ask_llm(
        "Summarize this function with purpose, inputs, outputs, major steps.",
        fn["source"]
    )


def summarize_file_structure(classes, functions):
    text = f"""
Classes: {list(c['name'] for c in classes)}
Functions: {list(f['name'] for f in functions)}
"""
    return ask_llm("Give a high-level architecture overview of this file.", text)


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def summarize_file(filepath):
    # load code
    with open(filepath, "r", encoding="utf8") as f:
        source = f.read()

    parser, language = load_parser_for_file(filepath)
    tree = parser.parse(source.encode())

    classes, functions = extract_symbols(tree, language, source)

    # Summaries
    class_summaries = {c["name"]: summarize_class(c) for c in classes}
    function_summaries = {f["name"]: summarize_function(f) for f in functions}
    file_summary = summarize_file_structure(classes, functions)

    out = filepath + "_SUMMARY.md"
    with open(out, "w", encoding="utf8") as f:
        f.write("# File Summary\n\n")
        f.write(file_summary + "\n\n")

        f.write("## Classes\n")
        for name, summary in class_summaries.items():
            f.write(f"### {name}\n{summary}\n\n")

        f.write("## Functions\n")
        for name, summary in function_summaries.items():
            f.write(f"### {name}\n{summary}\n\n")

    print("Saved summary →", out)


if __name__ == "__main__":
    path = input("Enter path to source file: ").strip()
    summarize_file(path)
