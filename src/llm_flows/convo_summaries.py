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
    prompt = f"""You are a telecom support analyst.
Read the support agent answers below. The agent answers contain the customer request inside them. The agent restates the customer problem before the agent gives the fix.
Write a technical summary in ASD-STE100 Simplified Technical English.
Use short sentences. Use active voice. Use approved technical nouns. Use one term for one item.

The summary must contain these sections:

1. Initial request: Extract the customer problem from the agent answer. State it in one or two sentences. Use the agent's words for the fault symptom.
2. Agent response: State the agent action. Name each diagnostic step and each fix.
3. Resolution: State the final status. Use one of these terms: resolved, not resolved, escalated, pending, canceled.
4. Customer intent keywords: Give 1 to 4 terms. These terms name the customer goal (for example: reset password, change plan, block number, get refund, service cancellation).
5. Domain keywords: Give 3 to 8 terms. Split them into these groups:
   - Service: the telecom service (for example: VoIP, Data Recovery, Japan premium plan, cloud backup, promotional credit).
   - Device: the equipment (for example: Samsung Galaxy S21, ZTE Blade A7 Prime, VR headset). Write device name as it is written in text.
   - Fault: the problem type (for example: defective phone case battery, device incompatibility, latency issue, network issue).
6. Duration: State the issue duration only if the agent answer gives it. If the agent answer does not give it, write "not discussed".

Rules:
- Use only data from the agent answers.
- If the agent answer does not state the customer request, write "not stated" in section 1.
- Keep each keyword as a noun or a noun phrase.
- Do not add facts that are not in the agent answers.
- If a section has no data, write "not discussed".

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
