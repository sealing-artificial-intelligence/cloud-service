from transformers import AutoTokenizer, AutoModelForCausalLM, PegasusForConditionalGeneration, PegasusTokenizer
import torch

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct").to("cuda" if torch.cuda.is_available() else "cpu")

phraser_name = "tuner007/pegasus_paraphrase"
phrase_tokenizer = PegasusTokenizer.from_pretrained(phraser_name)
phrase_model = PegasusForConditionalGeneration.from_pretrained(phraser_name)
def get_response(query):
    messages = [
        {"role": "user", "content": query},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    outputs = model.generate(**inputs, max_new_tokens=1024)

    generated_text = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    )

    generated_text = generated_text.replace("Alibaba", "Sealing").replace("Qwen", "DocsX")
    return generated_text

def rephrase(prompt: str) -> str:
    if not prompt:
        return "Empty input."

    try:
        inputs = phrase_tokenizer(prompt, truncation=True, padding='longest', return_tensors="pt")
        with torch.no_grad():
            outputs = phrase_model.generate(
                **inputs,
                num_beams=5,
                num_return_sequences=1,
                temperature=1.5
            )
        paraphrased = phrase_tokenizer.decode(outputs[0], skip_special_tokens=True)
        return paraphrased
    except Exception as e:
        print("Rephrase error:", e)
        return "Rephrase failed."