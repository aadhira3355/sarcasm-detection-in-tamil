import pandas as pd
import json

# Your COMET generator class (keep as-is, it works!)
class COMetCommonsenseGenerator:
    def __init__(self, tokenizer, model):
        self.tokenizer = tokenizer
        self.model = model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        print(f"COMET initialized on {self.device}")

    def prepare_input_for_comet(self, sentence):
        sentence = sentence.lower().strip()
        if "l.a." in sentence or "la" in sentence:
            sentence = sentence.replace("l.a.", "PersonX").replace("la", "PersonX")
        elif any(entity in sentence for entity in ["clippers", "versace", "whale"]):
            sentence = f"PersonX {sentence}"
        else:
            sentence = f"PersonX {sentence}"
        return sentence

    def generate_commonsense(self, english_sentence):
        relations = ["xIntent", "xEffect", "xReact", "oReact", "oWant"]
        knowledge = {}
        comet_input = self.prepare_input_for_comet(english_sentence)

        for relation in relations:
            input_text = f"{comet_input} [GEN] {relation}"
            inputs = self.tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=64,
                    num_beams=5,
                    early_stopping=True,
                    do_sample=True,
                    temperature=0.8,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            clean_knowledge = generated.replace(input_text, "").strip()
            knowledge[relation] = clean_knowledge if clean_knowledge else "none"

        return knowledge

# Initialize generator (assuming you have tokenizer and model loaded)
comet_generator = COMetCommonsenseGenerator(tokenizer, model)

# FIXED CSV PROCESSING FUNCTION
def process_csv_with_commonsense(input_csv, output_csv):
    """Process CSV and add commonsense knowledge columns"""

    # Load existing CSV
    df = pd.read_csv(input_csv, encoding='utf-8')
    print(f"Loaded {len(df)} rows from {input_csv}")

    # Initialize commonsense columns
    df['xIntent'] = ""
    df['xEffect'] = ""
    df['xReact'] = ""
    df['oReact'] = ""
    df['oWant'] = ""

    # Process each row
    for idx, row in df.iterrows():
        print(f"Processing {idx+1}/{len(df)}: {row['headline'][:50]}...")

        try:
            # Generate commonsense knowledge
            knowledge = comet_generator.generate_commonsense(row['headline'])

            # Add to dataframe
            df.at[idx, 'xIntent'] = knowledge.get('xIntent', 'none')
            df.at[idx, 'xEffect'] = knowledge.get('xEffect', 'none')
            df.at[idx, 'xReact'] = knowledge.get('xReact', 'none')
            df.at[idx, 'oReact'] = knowledge.get('oReact', 'none')
            df.at[idx, 'oWant'] = knowledge.get('oWant', 'none')

            print(f"  ✅ Generated: {knowledge}")

        except Exception as e:
            print(f"  ❌ Error: {e}")
            df.at[idx, 'xIntent'] = 'error'
            df.at[idx, 'xEffect'] = 'error'
            df.at[idx, 'xReact'] = 'error'
            df.at[idx, 'oReact'] = 'error'
            df.at[idx, 'oWant'] = 'error'

    # Save enhanced CSV
    df.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"\n✅ Enhanced CSV saved to: {output_csv}")

    # Show sample results
    sample_cols = ['headline', 'is_sarcastic', 'xIntent', 'xEffect', 'xReact']
    print("\n📖 Sample results:")
    print(df[sample_cols].head(3))

    return df

# RUN THE PROCESSING
result_df = process_csv_with_commonsense(
    'tamil_headlines_with_parsing.csv',
    'tamil_headlines_with_full_commonsense.csv'
)
