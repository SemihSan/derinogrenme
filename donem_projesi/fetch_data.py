"""Download and verify the pinned original data file."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = ("https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/"
       "resolve/430d1a8/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv")
SHA256 = "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"


if __name__ == "__main__":
    with urlopen(URL, timeout=120) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("Bitext dosyası beklenen SHA-256 özeti ile eşleşmiyor.")
    path = Path("data/bitext.csv")
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(content)
    print(path)
