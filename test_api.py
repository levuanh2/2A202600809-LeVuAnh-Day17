import sys
sys.path.insert(0, 'src')

from config import load_config
from model_provider import build_chat_model

config = load_config()

print("=== PROVIDER VALIDATION ===")
print(f"Provider: {config.model.provider}")
print(f"Model: {config.model.model_name}")
api_key_status = "SET" if config.model.api_key else "NOT SET"
print(f"API Key: {api_key_status}")
print()

try:
    model = build_chat_model(config.model)
    print("Model built successfully")

    response = model.invoke("Reply with exactly: LIVE_OK")
    print(f"Response: {response.content}")

    if "LIVE_OK" in response.content:
        print("=== API STATUS: LIVE ===")
    else:
        print("=== API STATUS: RESPONSE UNEXPECTED ===")

except Exception as e:
    print(f"ERROR: {e}")
    print("=== API STATUS: FAILED ===")
