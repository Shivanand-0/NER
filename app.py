import gradio as gr
from transformers import pipeline

# Load the Hugging Face NER pipeline
# 'aggregation_strategy="simple"' merges sub-word tokens into complete words/phrases
try:
    ner_pipe = pipeline(
        "ner", 
        model="dbmdz/bert-large-cased-finetuned-conll03-english", 
        aggregation_strategy="simple"
    )
except Exception as e:
    print(f"Error loading model: {e}")

# Entity mapping for user-friendly UI labels
ENTITY_MAPPING = {
    "PER": "PERSON",
    "ORG": "ORGANIZATION",
    "LOC": "LOCATION",
    "MISC": "MISCELLANEOUS"
}

def analyze_text(text):
    if not text.strip():
        return {"text": text, "entities": []}
    
    # Run pipeline
    raw_entities = ner_pipe(text)
    
    processed_entities = []
    for ent in raw_entities:
        processed_entities.append({
            "entity": ENTITY_MAPPING.get(ent['entity_group'], ent['entity_group']),
            "start": ent['start'],
            "end": ent['end']
        })
        
    return {"text": text, "entities": processed_entities}

# Sample examples for user testing
examples = [
    ["Elon Musk and SpaceX plan to launch rockets from Boca Chica, Texas in December."],
    ["Google was founded by Larry Page and Sergey Brin while they were Ph.D. students at Stanford University."]
]

# Build custom Gradio Interface using Blocks
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🏷️ Named Entity Recognition (NER) Tagger")
    gr.Markdown(
        "Extract real-world objects like **People**, **Organizations**, and **Locations** from your text instantly using Hugging Face's Transformers pipeline."
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            text_input = gr.Textbox(
                label="Input Text", 
                placeholder="Enter or paste your text here...", 
                lines=6,
                value=examples[0][0]
            )
            submit_btn = gr.Button("Analyze Text", variant="primary")
            
        with gr.Column(scale=1):
            # Native Gradio component to display highlighted entities elegantly
            text_output = gr.HighlightedText(
                label="Extracted Entities",
                combine_adjacent=False,
                show_legend=True
            )
            
    # Set up examples component
    gr.Examples(
        examples=examples,
        inputs=text_input
    )
    
    # Wire the button trigger
    submit_btn.click(
        fn=analyze_text, 
        inputs=text_input, 
        outputs=text_output
    )

# Launch the app
if __name__ == "__main__":
    demo.launch()