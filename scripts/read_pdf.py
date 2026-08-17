import fitz
import sys

def read_pdf(pdf_path, output_txt):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    
    with open(output_txt, 'w', encoding='utf-8') as f:
        f.write(text)

if __name__ == "__main__":
    pdf_path = "Membrane_Equations_Comprehensive (1).pdf"
    output_txt = "Membrane_Equations_Comprehensive.txt"
    read_pdf(pdf_path, output_txt)
    print(f"Text extracted to {output_txt}")
