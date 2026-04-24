import os
import sys
 
try:
    from anthropic import Anthropic, APIError, AuthenticationError
except ImportError:
    print("ERROR: The 'anthropic' package is not installed.")
    print("Install it with:  pip install anthropic")
    sys.exit(1)
 
 
# The model to use. claude-opus-4-7 is the most capable model in the Claude 4.7
# family. For cheaper/faster testing, swap to "claude-haiku-4-5-20251001".
MODEL = "claude-opus-4-7"
 
 
def get_client() -> Anthropic:
    """Create an Anthropic client. The SDK reads ANTHROPIC_API_KEY automatically."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY environment variable is not set.")
        print("Set it and reopen your terminal, then re-run this script.")
        sys.exit(1)
    return Anthropic()  # picks up the key from the environment
 
 
def basic_message(client: Anthropic, prompt: str) -> None:
    """Send a single prompt and print the response."""
    print(f"\n--- Basic message test (model: {MODEL}) ---")
    print(f"You: {prompt}")
 
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
 
    # response.content is a list of content blocks. For a plain text reply,
    # the first block has a `.text` attribute.
    reply = response.content[0].text
    print(f"Claude: {reply}")
 
    # Token usage is useful for understanding cost.
    usage = response.usage
    print(f"\n[tokens — input: {usage.input_tokens}, output: {usage.output_tokens}]")
 
 
def streaming_message(client: Anthropic, prompt: str) -> None:
    """Stream the response token-by-token, the way you'd see it in a chat UI."""
    print(f"\n--- Streaming test ---")
    print(f"You: {prompt}")
    print("Claude: ", end="", flush=True)
 
    with client.messages.stream(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text_chunk in stream.text_stream:
            print(text_chunk, end="", flush=True)
    print()  # newline after the streamed response
 
 
def multi_turn_conversation(client: Anthropic) -> None:
    """Demonstrate a multi-turn conversation with a system prompt."""
    print("\n--- Multi-turn conversation test ---")
 
    system_prompt = (
        "You are a concise senior software engineer. "
        "Keep answers under 3 sentences unless asked for code."
    )
 
    # The API is stateless — you send the full message history every turn.
    history = [
        {"role": "user", "content": "What's the difference between a list and a tuple in Python?"},
    ]
 
    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        system=system_prompt,
        messages=history,
    )
    assistant_reply = response.content[0].text
    print(f"You: {history[-1]['content']}")
    print(f"Claude: {assistant_reply}")
 
    # Add the assistant's reply to history, then send a follow-up.
    history.append({"role": "assistant", "content": assistant_reply})
    history.append({"role": "user", "content": "Give me a one-line example of each."})
 
    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        system=system_prompt,
        messages=history,
    )
    print(f"\nYou: {history[-1]['content']}")
    print(f"Claude: {response.content[0].text}")
 
def main() -> None:
    client = get_client()
 
    # If the user passed a prompt on the command line, just run that one and exit.
    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:])
        try:
            basic_message(client, prompt)
        except AuthenticationError:
            print("ERROR: Your API key was rejected. Double-check ANTHROPIC_API_KEY.")
            sys.exit(1)
        except APIError as e:
            print(f"API error: {e}")
            sys.exit(1)
        return
 
    '''
    Step 1 (Generation): A single structured prompt → 
    LLM (with Instructor for schema-safe output) → 
    Q&A items that conform to the 7-field schema defined below. 
    The prompt is parameterized by repair category so all 5 categories are covered. 
    '''

    # Otherwise, run all three demo tests.
    try:
        basic_message(client, "In one sentence, what is the Anthropic API?")
        #streaming_message(client, "Count from 1 to 5, one number per line.")
        #multi_turn_conversation(client)
        #print("\nAll tests completed successfully.")
    except AuthenticationError:
        print("\nERROR: Your API key was rejected. Double-check ANTHROPIC_API_KEY.")
        sys.exit(1)
    except APIError as e:
        print(f"\nAPI error: {e}")
        sys.exit(1)
 
 
if __name__ == "__main__":
    main()