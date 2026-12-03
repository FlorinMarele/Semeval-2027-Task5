import csv
import os
import re
import sys

SPACY_MODELS = ("en_core_web_md", "en_core_web_sm", "en_core_web_lg")


# =============================================================================
# STEP 0 - Load the spaCy English model (tries md, then sm, then lg)
# Returns None if spaCy / the model is not installed: the app then still works,
# but only shows Raw text + Cleaning + a simple whitespace Tokenization.
# =============================================================================
def load_nlp():
    try:
        import spacy
    except ImportError:
        return None, None
    for name in SPACY_MODELS:
        try:
            return spacy.load(name, disable=["ner"]), name
        except Exception:
            continue
    return None, None


# =============================================================================
# STEP 1 - Cleaning
# lower-case, punctuation removed, extra spaces collapsed.
# Same behaviour as the reference file:  "government 's" -> "government s"
# =============================================================================
def simple_clean(text):
    text = text.replace("&quot;", " ")
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


# =============================================================================
# Reading sentences from a file (any format)
# Returns a list of dicts: {"text": ..., "id": optional, "pv": optional}
# =============================================================================
def read_sentences_file(path):
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        content = f.read()
    lines = [l for l in content.splitlines()]
    ext = os.path.splitext(path)[1].lower()

    # Table with a "Context" column (e.g. en-pv-train.tsv)
    if ext in (".tsv", ".csv") and lines:
        sep = "\t" if ext == ".tsv" else ","
        header = [h.strip() for h in lines[0].split(sep)]
        if "Context" in header:
            ci = header.index("Context")
            ii = header.index("ContextID") if "ContextID" in header else None
            pi = header.index("ParticleVerb") if "ParticleVerb" in header else None
            rows = []
            for line in lines[1:]:
                if not line.strip():
                    continue
                cells = line.split(sep)
                if len(cells) <= ci:
                    continue
                rows.append({
                    "text": cells[ci].strip(),
                    "id": cells[ii].strip() if ii is not None and len(cells) > ii else None,
                    "pv": cells[pi].strip() if pi is not None and len(cells) > pi else None,
                })
            return rows

    # Anything else: one sentence per line
    return [{"text": l.strip(), "id": None, "pv": None} for l in lines if l.strip()]


# =============================================================================
# Text typed in the box -> list of sentences
# One sentence per line. If split_sentences is True and spaCy is available,
# long lines (paragraphs) are further split into sentences.
# =============================================================================
def text_to_sentences(text, nlp=None, split_sentences=False):
    items = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if split_sentences:
            if nlp is not None and nlp.has_pipe("parser"):
                parts = [s.text.strip() for s in nlp(line).sents]
            else:
                parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", line)
            items.extend({"text": p.strip(), "id": None, "pv": None} for p in parts if p.strip())
        else:
            items.append({"text": line, "id": None, "pv": None})
    return items


# =============================================================================
# STEPS 2-3 - Tokenization + Lemmatization, and the final report
# As in the reference file, the steps are applied on the CLEANED sentence.
# =============================================================================
def processing_report(items, nlp, progress=None):
    cleaned = [simple_clean(it["text"]) for it in items]
    docs = nlp.pipe(cleaned, batch_size=64) if nlp is not None else [None] * len(cleaned)
    total = len(items)
    out = [f"Sentence processing - {total} sentences", "=" * 70]
    if nlp is None:
        out.append("(spaCy model not installed: lemmatization is not available)")
    out.append("")
    for n, (it, clean, doc) in enumerate(zip(items, cleaned, docs), 1):
        head = f"[{n}/{total}]"
        if it.get("id"):
            head += f" ContextID {it['id']}"
        if it.get("pv"):
            head += f" | {it['pv']}"
        out.append(head)
        out.append("Raw text:        " + it["text"])
        out.append("Cleaning:        " + clean)
        if doc is not None:
            toks = [t for t in doc if not t.is_space]
            out.append("Tokenization:    " + " | ".join(t.text for t in toks))
            out.append("Lemmatization:   " + " ".join(t.lemma_ for t in toks))
        else:
            out.append("Tokenization:    " + " | ".join(clean.split()))
        out.append("")
        if progress and n % 50 == 0:
            progress(n, total)
    return "\n".join(out)


# =============================================================================
# Window (tkinter)
# =============================================================================
def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext

    state = {"nlp": None, "loaded": False, "items": None, "report": ""}
    root = tk.Tk()
    root.title("English sentence processing (NLP pipeline)")
    root.geometry("980x760")
    split_var = tk.BooleanVar(value=False)
    status = tk.StringVar(value="Type or paste sentences (one per line), or load a file.")

    def get_nlp():
        if not state["loaded"]:
            status.set("Loading spaCy model...")
            root.update()
            nlp, name = load_nlp()
            state["nlp"], state["loaded"] = nlp, True
            if nlp is None:
                messagebox.showwarning(
                    "spaCy model not found",
                    "spaCy / the English model is not installed.\nOnly Cleaning will be shown.\n\n"
                    "Install with:\n  pip install spacy\n  python -m spacy download en_core_web_md")
            else:
                status.set(f"Model loaded: {name}")
        return state["nlp"]

    def safe(fn):
        def wrapper():
            try:
                fn()
            except Exception as e:
                messagebox.showerror("Something went wrong", str(e))
        return wrapper

    def show_report(items):
        nlp = get_nlp()
        status.set(f"Processing {len(items)} sentences...")
        root.update()
        report = processing_report(items, nlp, lambda n, t: (status.set(f"Processing {n}/{t}..."), root.update()))
        state["report"] = report
        output.configure(state="normal")
        output.delete("1.0", tk.END)
        output.insert("1.0", report)
        output.configure(state="disabled")
        status.set(f"Done: {len(items)} sentences processed.")

    def process_typed():
        text = input_box.get("1.0", tk.END)
        items = text_to_sentences(text, get_nlp() if split_var.get() else None, split_var.get())
        if not items:
            raise ValueError("Write or paste at least one sentence.")
        show_report(items)

    def load_file():
        path = filedialog.askopenfilename(
            title="Choose a file",
            filetypes=[("Text / TSV / CSV", "*.txt *.tsv *.csv"), ("All files", "*.*")])
        if not path:
            return
        items = read_sentences_file(path)
        if not items:
            raise ValueError("No sentences found in this file.")
        status.set(f"Loaded {len(items)} sentences from {os.path.basename(path)}")
        show_report(items)

    def save_report():
        if not state["report"]:
            raise ValueError("Nothing to save yet. Process some sentences first.")
        path = filedialog.asksaveasfilename(
            defaultextension=".txt", initialfile="sentence_processing_en.txt",
            filetypes=[("Text", "*.txt")])
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write(state["report"])
        status.set(f"Saved: {path}")

    def clear_all():
        input_box.delete("1.0", tk.END)
        output.configure(state="normal")
        output.delete("1.0", tk.END)
        output.configure(state="disabled")
        state["report"] = ""
        status.set("Cleared.")

    tk.Label(root, text="Input sentences (one per line):", font=("Segoe UI", 11)).pack(
        anchor="w", padx=12, pady=(10, 0))
    input_box = scrolledtext.ScrolledText(root, height=7, font=("Consolas", 10), wrap="word")
    input_box.pack(fill="x", padx=12, pady=4)

    bar = tk.Frame(root)
    bar.pack(fill="x", padx=12, pady=4)
    for text, fn in [("Process typed sentences", process_typed), ("Load file...", load_file),
                     ("Save report (.txt)", save_report), ("Clear", clear_all)]:
        tk.Button(bar, text=text, command=safe(fn), font=("Segoe UI", 10)).pack(side="left", padx=(0, 6))
    tk.Checkbutton(bar, text="Split paragraphs into sentences", variable=split_var).pack(side="left", padx=10)

    tk.Label(root, text="Result:", font=("Segoe UI", 11)).pack(anchor="w", padx=12)
    output = scrolledtext.ScrolledText(root, font=("Consolas", 10), wrap="word", state="disabled")
    output.pack(fill="both", expand=True, padx=12, pady=4)
    tk.Label(root, textvariable=status, anchor="w").pack(fill="x", padx=12, pady=(0, 8))
    root.mainloop()


def cli(argv):
    nlp, name = load_nlp()
    if nlp is None:
        print("! spaCy English model not found: only Cleaning is available.", file=sys.stderr)
    items = read_sentences_file(argv[1])
    report = processing_report(items, nlp)
    if len(argv) > 2:
        with open(argv[2], "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Saved: {argv[2]} ({len(items)} sentences)")
    else:
        print(report)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cli(sys.argv)
    else:
        main()
