import requests
import sys


API_URL = "http://127.0.0.1:8000/intent"


def test_intent(sentence: str) -> None:
    try:
        response = requests.post(API_URL, json={"sentence": sentence})
        response.raise_for_status()
        result = response.json()

        print(f"\n{'='*80}")
        print(f"Input: {sentence}")
        print(f"{'='*80}")
        print(f"Intent:     {result['intent']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"\nAll probabilities:")
        for intent, prob in sorted(result['probabilities'].items(), key=lambda x: -x[1]):
            print(f"  {intent:15s} {prob:.4f}")
        print(f"{'='*80}\n")

    except requests.exceptions.ConnectionError:
        print("ERROR: Cannot connect to API. Make sure the server is running (python main.py)")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Test single sentence from command line
        sentence = " ".join(sys.argv[1:])
        test_intent(sentence)
    else:
        # Interactive mode
        print("Intent Classifier - Interactive Test Mode")
        print("Type 'quit' or 'exit' to stop\n")

        while True:
            try:
                sentence = input("Enter sentence: ").strip()
                if sentence.lower() in ["quit", "exit", ""]:
                    print("Goodbye!")
                    break
                test_intent(sentence)
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break

