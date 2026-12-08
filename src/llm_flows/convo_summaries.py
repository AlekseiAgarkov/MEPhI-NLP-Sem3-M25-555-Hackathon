import torch


def summarize_conversation(conversation_text: str, tokenizer, model) -> str:
    prompt = f"""You are a telecom support analyst. Read the conversation below. Write a technical summary in ASD-STE100 Simplified Technical English.

Use short sentences. Use active voice. Use approved technical nouns.

The summary must contain:
1. Client initial request
2. Agent response
3. Resolution
4. Customer intent description
5. Keywords for services and problems

Conversation:
{conversation_text}

Technical summary:"""

    messages = [
        {"role": "system", "content": "You are a telecom support analyst. Follow ASD-STE100 rules strictly."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages,
                                         tokenize=False,
                                         enable_thinking=False,
                                         add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


def summarize_agent_conversation(conversation_text: str, tokenizer, model) -> str:
    prompt = f"""You are telecom support analyst.
Read support angent answers below. Write a technical summary of the conversation in ASD-STE100 Simplified Technical English.
Use short sentences. Use active voice. Use approved technical nouns.

The summary must contain:
1. Client's initial request
2. Agent's response
3. Resolution
4. Customer intent description
5. Keywords for services and problems in order of appearance

Conversation:
{conversation_text}

Technical summary:"""

    messages = [
        {"role": "system", "content": "You are a telecom support analyst. Follow ASD-STE100 rules strictly."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages,
                                         tokenize=False,
                                         enable_thinking=False,
                                         add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
