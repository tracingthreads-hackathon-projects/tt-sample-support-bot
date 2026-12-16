"""Pet store support bot: answers customer questions from the store policy with OpenAI."""

from openai import OpenAI

from llm import settings

POLICY = "Paws & Co: open 9am-7pm daily. Returns within 30 days with receipt. Free delivery over $50."


def main() -> None:
    s = settings()
    client = OpenAI(api_key=s["api_key"], base_url=s["base_url"])
    for q in ["Can I return a dog bed after two weeks?", "Do you deliver for free?"]:
        r = client.chat.completions.create(
            model=s["model"],
            max_tokens=60,
            messages=[{"role": "system", "content": "Answer from this policy: " + POLICY}, {"role": "user", "content": q}],
        )
        print(q, "->", r.choices[0].message.content.strip())


if __name__ == "__main__":
    main()
