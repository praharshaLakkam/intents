from fastapi.testclient import TestClient

from main import app


def run_smoke_tests() -> None:
    client = TestClient(app)

    examples = [
        "Show billing details for keycode 27AEONLN835DD59C47A0",
        "How many orders did SuperOps place in the last month",
        "Was an opportunity created for order MSP0076356249",
        "Suggest luxury resorts in Maldives",
    ]

    for text in examples:
        response = client.post("/intent", json={"sentence": text})
        response.raise_for_status()
        body = response.json()
        print(f"Input: {text}")
        print(f" -> intent={body['intent']} confidence={body['confidence']:.4f}")


if __name__ == "__main__":
    run_smoke_tests()

