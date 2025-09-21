
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import json
import numpy as np
from typing import List, Dict, Tuple, Optional
import re

class COMETKnowledgeIntegrator:
    def __init__(self, model_name="allenai/comet-atomic_2020_BART"):
        """Initialize COMET model for commonsense knowledge generation"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.knowledge_cache = {}
        self._load_model()

        # Tamil-English concept mapping for cross-lingual knowledge
        self.tamil_concept_map = self._create_concept_mapping()

    def _load_model(self):
        """Load COMET model and tokenizer"""
        try:
            print(f"Loading COMET model: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            print("✅ COMET model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading COMET model: {e}")
            # Fallback to a lighter model or mock implementation
            self._create_mock_comet()

    def _create_mock_comet(self):
        """Create mock COMET for demonstration purposes"""
        print("🔄 Creating mock COMET implementation for demonstration")
        self.mock_mode = True

        # Predefined knowledge templates
        self.mock_knowledge = {
            "xIntent": ["to express frustration", "to show sarcasm", "to be funny", "to criticize"],
            "xReact": ["feels annoyed", "finds it amusing", "feels skeptical", "becomes frustrated"],
            "xEffect": ["others laugh", "creates awkwardness", "starts argument", "builds tension"],
            "xWant": ["wants attention", "wants to make a point", "wants to be clever", "wants reaction"],
            "xNeed": ["needs context", "needs audience", "needs timing", "needs situation"]
        }

    def _create_concept_mapping(self) -> Dict[str, str]:
        """Create Tamil to English concept mapping for cross-lingual knowledge"""
        return {
            # Emotions in Tamil -> English
            "மகிழ்ச்சி": "happiness",
            "கோபம்": "anger", 
            "வருத்தம்": "sadness",
            "பயம்": "fear",
            "ஆச்சரியம்": "surprise",
            "வெறுப்பு": "disgust",

            # Actions in Tamil -> English
            "சிரிக்க": "laugh",
            "அழ": "cry",
            "கோபம்": "get angry",
            "மகிழ்": "be happy",
            "ஓட": "run",
            "நட": "walk",

            # Objects in Tamil -> English
            "புத்தகம்": "book",
            "கார்": "car",
            "வீடு": "house",
            "உணவு": "food",
            "தண்ணீர்": "water",
            "பணம்": "money",

            # Social concepts
            "நண்பர்": "friend",
            "குடும்பம்": "family",
            "வேலை": "work",
            "பள்ளி": "school",
            "காதல்": "love",
            "திருமணம்": "marriage"
        }

    def extract_tamil_concepts(self, text: str) -> List[str]:
        """Extract key Tamil concepts from text for knowledge generation"""
        concepts = []

        # Extract Tamil words (characters in Tamil Unicode range)
        tamil_words = re.findall(r'[\u0B80-\u0BFF]+', text)

        for word in tamil_words:
            # Check if word is in our concept mapping
            if word in self.tamil_concept_map:
                concepts.append(self.tamil_concept_map[word])
            else:
                # Add the Tamil word itself for potential processing
                concepts.append(word)

        # Also extract English words for code-mixed text
        english_words = re.findall(r'[a-zA-Z]+', text)
        concepts.extend(english_words)

        return list(set(concepts))  # Remove duplicates

    def generate_knowledge(self, text: str, relations: List[str] = None) -> Dict[str, List[str]]:
        """Generate commonsense knowledge for given text"""
        if relations is None:
            relations = ["xIntent", "xReact", "xEffect", "xWant", "xNeed"]

        # Extract concepts from Tamil text
        concepts = self.extract_tamil_concepts(text)

        knowledge = {}

        if hasattr(self, 'mock_mode') and self.mock_mode:
            return self._generate_mock_knowledge(text, concepts, relations)

        # Generate knowledge using COMET model
        for relation in relations:
            knowledge[relation] = []

            # Generate knowledge for main text
            for concept in concepts[:3]:  # Limit to top 3 concepts
                query = f"{concept} {relation}"
                generated = self._query_comet(query)
                if generated:
                    knowledge[relation].extend(generated)

            # Remove duplicates and limit results
            knowledge[relation] = list(set(knowledge[relation]))[:5]

        return knowledge

    def _query_comet(self, query: str, max_length: int = 50, num_beams: int = 5) -> List[str]:
        """Query COMET model with given input"""
        try:
            # Tokenize input
            inputs = self.tokenizer.encode(
                query, 
                return_tensors="pt", 
                max_length=512, 
                truncation=True
            ).to(self.device)

            # Generate responses
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=max_length,
                    num_beams=num_beams,
                    num_return_sequences=min(3, num_beams),
                    early_stopping=True,
                    do_sample=True,
                    temperature=0.8
                )

            # Decode responses
            responses = []
            for output in outputs:
                response = self.tokenizer.decode(output, skip_special_tokens=True)
                # Remove the input query from response
                response = response.replace(query, "").strip()
                if response and len(response) > 3:
                    responses.append(response)

            return responses

        except Exception as e:
            print(f"Error querying COMET: {e}")
            return []

    def _generate_mock_knowledge(self, text: str, concepts: List[str], relations: List[str]) -> Dict[str, List[str]]:
        """Generate mock knowledge for demonstration"""
        knowledge = {}

        # Simple heuristics for sarcasm-related knowledge
        is_positive_text = any(word in text.lower() for word in ['good', 'great', 'nice', 'அழகு', 'நல்ல', 'சூப்பர்'])
        has_exclamation = '!' in text
        has_question = '?' in text

        for relation in relations:
            if relation == "xIntent":
                if has_exclamation and is_positive_text:
                    knowledge[relation] = ["to express sarcasm", "to show disbelief", "to mock"]
                else:
                    knowledge[relation] = ["to communicate", "to express opinion"]

            elif relation == "xReact":
                if has_exclamation:
                    knowledge[relation] = ["feels sarcastic", "finds it ironic", "feels amused"]
                else:
                    knowledge[relation] = ["feels normal", "has neutral reaction"]

            elif relation == "xEffect":
                knowledge[relation] = ["others understand the tone", "creates social tension", "makes others think"]

            elif relation == "xWant":
                knowledge[relation] = ["wants to make a point", "wants attention", "wants to be understood"]

            elif relation == "xNeed":
                knowledge[relation] = ["needs context", "needs social awareness", "needs appropriate timing"]

        return knowledge

    def create_knowledge_embeddings(self, knowledge: Dict[str, List[str]]) -> torch.Tensor:
        """Create embeddings for generated knowledge"""
        # Flatten all knowledge into a single list
        all_knowledge = []
        for relation, items in knowledge.items():
            for item in items:
                all_knowledge.append(f"{relation}: {item}")

        if not all_knowledge:
            return torch.zeros(1, 768)  # Return zero embedding if no knowledge

        # Use simple averaging of token embeddings as demonstration
        # In real implementation, you'd use a proper encoder
        embeddings = []
        for knowledge_text in all_knowledge:
            # Mock embedding: hash-based feature vector
            hash_value = hash(knowledge_text)
            embedding = torch.randn(768) * 0.1  # Small random values
            embedding[hash_value % 768] = 1.0  # Set one dimension based on hash
            embeddings.append(embedding)

        # Average all knowledge embeddings
        if embeddings:
            return torch.stack(embeddings).mean(dim=0).unsqueeze(0)
        else:
            return torch.zeros(1, 768)

    def augment_text_with_knowledge(self, text: str, max_knowledge_items: int = 10) -> Tuple[str, Dict]:
        """Augment text with relevant commonsense knowledge"""
        # Generate knowledge
        knowledge = self.generate_knowledge(text)

        # Create augmented representation
        augmented_features = {
            'original_text': text,
            'knowledge': knowledge,
            'knowledge_embedding': self.create_knowledge_embeddings(knowledge),
            'concepts': self.extract_tamil_concepts(text)
        }

        # Create knowledge-augmented text representation
        knowledge_text = ""
        item_count = 0
        for relation, items in knowledge.items():
            for item in items:
                if item_count < max_knowledge_items:
                    knowledge_text += f" {relation}: {item}."
                    item_count += 1

        augmented_text = f"{text} [KNOWLEDGE: {knowledge_text.strip()}]"

        return augmented_text, augmented_features

    def batch_generate_knowledge(self, texts: List[str]) -> List[Dict]:
        """Generate knowledge for multiple texts"""
        results = []
        for text in texts:
            knowledge = self.generate_knowledge(text)
            results.append(knowledge)
        return results

# Example usage
if __name__ == "__main__":
    comet = COMETKnowledgeIntegrator()

    sample_texts = [
        "அடடா! எவ்வளவு அழகான வேலை செய்திருக்கீங்க!",  # Sarcastic praise
        "வாவ் சூப்பர் ஆ இருக்கு da! Really nice work!",     # Mixed praise with sarcasm
        "நான் இன்று மிகவும் மகிழ்ச்சியாக இருக்கிறேன்"        # Genuine happiness
    ]

    for i, text in enumerate(sample_texts):
        print(f"\n{'='*60}")
        print(f"Text {i+1}: {text}")
        print(f"{'='*60}")

        # Extract concepts
        concepts = comet.extract_tamil_concepts(text)
        print(f"Extracted Concepts: {concepts}")

        # Generate knowledge
        knowledge = comet.generate_knowledge(text)
        print(f"Generated Knowledge:")
        for relation, items in knowledge.items():
            print(f"  {relation}: {items}")

        # Create augmented representation
        aug_text, features = comet.augment_text_with_knowledge(text)
        print(f"\nKnowledge Embedding Shape: {features['knowledge_embedding'].shape}")
        print(f"Augmented Text Preview: {aug_text[:100]}...")
