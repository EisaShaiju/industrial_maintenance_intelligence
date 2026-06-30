import os
import re
import zipfile
import fitz  # PyMuPDF

class CorpusLoader:
    def __init__(self, raw_dir="data/raw"):
        self.raw_dir = raw_dir

    def clean_text(self, text):
        """
        Converts to lowercase, strips punctuation, retains alphanumeric strings, 
        and normalizes whitespaces.
        """
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def extract_text_from_pdf(self, pdf_path):
        """Extracts text page-by-page from a target PDF file."""
        text = ""
        try:
            with fitz.open(pdf_path) as doc:
                for page in doc:
                    text += page.get_text() + " "
        except Exception as e:
            print(f"[-] Error parsing PDF {pdf_path}: {e}")
        return text

    def load_tokens(self, text8_name="text8.zip"):
        """Loads text8 zip file along with any PDFs in data/raw/ into a single token stream."""
        tokens = []
        text8_path = os.path.join(self.raw_dir, text8_name)
        
        # 1. Load baseline text8 corpus if present
        if os.path.exists(text8_path):
            print(f"[+] Extracting baseline corpus from {text8_name}...")
            if zipfile.is_zipfile(text8_path):
                with zipfile.ZipFile(text8_path, 'r') as z:
                    first_file = z.namelist()[0]
                    raw_text = z.read(first_file).decode('utf-8')
            else:
                with open(text8_path, 'r', encoding='utf-8') as f:
                    raw_text = f.read()
            tokens.extend(self.clean_text(raw_text).split())
        else:
            print(f"[-] {text8_name} not found in {self.raw_dir}. Proceeding with PDFs only.")

        # 2. Augment with domain-specific maintenance PDFs
        print("[+] Scanning for domain technical documents (*.pdf)...")
        pdf_count = 0
        for file in os.listdir(self.raw_dir):
            if file.endswith(".pdf"):
                pdf_count += 1
                pdf_path = os.path.join(self.raw_dir, file)
                print(f"    -> Extracting text from: {file}")
                raw_pdf_text = self.extract_text_from_pdf(pdf_path)
                cleaned_pdf_text = self.clean_text(raw_pdf_text)
                tokens.extend(cleaned_pdf_text.split())

        print(f"[+] Extraction complete. Total raw tokens collected: {len(tokens)}")
        return tokens