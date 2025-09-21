
import stanza
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
import networkx as nx
from torch_geometric.data import Data
import json

class TamilDependencyParser:
    def __init__(self):
        """Initialize Tamil dependency parser using Stanza"""
        self.parser = None
        self.relation_vocab = {}
        self.pos_vocab = {}
        self._load_parser()

    def _load_parser(self):
        """Load the Tamil dependency parser"""
        try:
            self.parser = stanza.Pipeline(
                lang='ta',
                processors='tokenize,pos,lemma,depparse',
                use_gpu=torch.cuda.is_available()
            )
        except Exception as e:
            print(f"Error loading Tamil parser: {e}")
            print("Downloading Tamil model...")
            stanza.download('ta')
            self.parser = stanza.Pipeline(
                lang='ta',
                processors='tokenize,pos,lemma,depparse',
                use_gpu=torch.cuda.is_available()
            )

    def parse_text(self, text: str) -> Dict:
        """Parse Tamil text and extract dependency information"""
        if not text or text.strip() == '':
            return self._empty_parse()

        try:
            doc = self.parser(text)
            return self._extract_dependencies(doc)
        except Exception as e:
            print(f"Parsing error for text: {text[:50]}... Error: {e}")
            return self._empty_parse()

    def _extract_dependencies(self, doc) -> Dict:
        """Extract dependency relations from parsed document"""
        dependencies = {
            'tokens': [],
            'pos_tags': [],
            'lemmas': [],
            'heads': [],
            'relations': [],
            'edges': [],
            'features': {}
        }

        token_id = 0
        for sentence in doc.sentences:
            sentence_start = token_id

            for word in sentence.words:
                dependencies['tokens'].append(word.text)
                dependencies['pos_tags'].append(word.pos)
                dependencies['lemmas'].append(word.lemma)

                # Head relationship (0-indexed, -1 for root)
                head = word.head - 1 + sentence_start if word.head > 0 else -1
                dependencies['heads'].append(head)
                dependencies['relations'].append(word.deprel)

                # Create edge for graph
                if head >= 0:
                    dependencies['edges'].append([head, token_id])

                token_id += 1

        # Extract syntactic features
        dependencies['features'] = self._extract_syntactic_features(dependencies)

        return dependencies

    def _extract_syntactic_features(self, deps: Dict) -> Dict:
        """Extract syntactic features relevant to sarcasm detection"""
        features = {}

        # Dependency relation counts
        rel_counts = {}
        for rel in deps['relations']:
            rel_counts[rel] = rel_counts.get(rel, 0) + 1

        features['rel_counts'] = rel_counts
        features['total_dependencies'] = len(deps['relations'])

        # POS tag patterns
        pos_counts = {}
        for pos in deps['pos_tags']:
            pos_counts[pos] = pos_counts.get(pos, 0) + 1

        features['pos_counts'] = pos_counts

        # Syntactic complexity measures
        features['dependency_depth'] = self._calculate_dependency_depth(deps)
        features['branching_factor'] = self._calculate_branching_factor(deps)

        # Sarcasm-relevant patterns
        features['negation_count'] = sum(1 for rel in deps['relations'] if 'neg' in rel.lower())
        features['discourse_markers'] = self._count_discourse_markers(deps['tokens'], deps['pos_tags'])
        features['question_patterns'] = self._detect_question_patterns(deps['relations'], deps['pos_tags'])

        return features

    def _calculate_dependency_depth(self, deps: Dict) -> int:
        """Calculate maximum dependency tree depth"""
        if not deps['heads']:
            return 0

        def get_depth(idx, visited=None):
            if visited is None:
                visited = set()
            if idx in visited or idx < 0 or idx >= len(deps['heads']):
                return 0
            visited.add(idx)
            head = deps['heads'][idx]
            if head < 0:  # Root
                return 1
            return 1 + get_depth(head, visited)

        max_depth = 0
        for i in range(len(deps['heads'])):
            depth = get_depth(i)
            max_depth = max(max_depth, depth)

        return max_depth

    def _calculate_branching_factor(self, deps: Dict) -> float:
        """Calculate average branching factor of dependency tree"""
        if not deps['heads']:
            return 0.0

        children_count = {}
        for head in deps['heads']:
            if head >= 0:
                children_count[head] = children_count.get(head, 0) + 1

        if not children_count:
            return 0.0

        return np.mean(list(children_count.values()))

    def _count_discourse_markers(self, tokens: List[str], pos_tags: List[str]) -> int:
        """Count discourse markers that might indicate sarcasm"""
        discourse_markers = {
            'ஆனால்', 'என்றாலும்', 'அதுவும்', 'அப்படியானால்', 
            'எனினும்', 'ஆயினும்', 'அதற்காக', 'அதனால்'
        }

        count = 0
        for token in tokens:
            if token.lower() in discourse_markers:
                count += 1

        return count

    def _detect_question_patterns(self, relations: List[str], pos_tags: List[str]) -> int:
        """Detect question patterns in syntax"""
        question_indicators = 0

        # Count question-related dependency relations
        for rel in relations:
            if any(q in rel.lower() for q in ['aux', 'mark']):
                question_indicators += 1

        # Count question words in POS tags
        for pos in pos_tags:
            if 'WP' in pos or 'WRB' in pos:  # Question pronouns/adverbs
                question_indicators += 1

        return question_indicators

    def _empty_parse(self) -> Dict:
        """Return empty parse structure"""
        return {
            'tokens': [],
            'pos_tags': [],
            'lemmas': [],
            'heads': [],
            'relations': [],
            'edges': [],
            'features': {}
        }

    def create_dependency_graph(self, dependencies: Dict) -> Data:
        """Convert dependency parse to PyTorch Geometric graph"""
        if not dependencies['tokens']:
            # Return empty graph
            return Data(x=torch.empty(0, 1), edge_index=torch.empty(2, 0, dtype=torch.long))

        num_nodes = len(dependencies['tokens'])

        # Node features: combine POS and relation information
        node_features = []
        for i in range(num_nodes):
            # Simple encoding: POS tag hash
            pos_feature = hash(dependencies['pos_tags'][i]) % 100
            node_features.append([pos_feature])

        # Edge indices
        if dependencies['edges']:
            edge_index = torch.tensor(dependencies['edges'], dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.empty(2, 0, dtype=torch.long)

        # Edge attributes: dependency relations
        edge_attr = []
        for edge in dependencies['edges']:
            head, child = edge
            rel_feature = hash(dependencies['relations'][child]) % 50
            edge_attr.append([rel_feature])

        edge_attr = torch.tensor(edge_attr, dtype=torch.float) if edge_attr else torch.empty(0, 1)

        return Data(
            x=torch.tensor(node_features, dtype=torch.float),
            edge_index=edge_index,
            edge_attr=edge_attr,
            num_nodes=num_nodes
        )

    def batch_parse(self, texts: List[str]) -> List[Dict]:
        """Parse multiple texts efficiently"""
        results = []
        for text in texts:
            parsed = self.parse_text(text)
            results.append(parsed)
        return results

# Example usage
if __name__ == "__main__":
    parser = TamilDependencyParser()

    sample_texts = [
        "அடடா! எவ்வளவு அழகான வேலை செய்திருக்கீங்க!",
        "வாவ் சூப்பர் ஆ இருக்கு da!",
        "நான் இன்று மகிழ்ச்சியாக இருக்கிறேன்"
    ]

    for i, text in enumerate(sample_texts):
        print(f"\nParsing Text {i+1}: {text}")
        parsed = parser.parse_text(text)
        print(f"Tokens: {parsed['tokens']}")
        print(f"POS Tags: {parsed['pos_tags']}")
        print(f"Relations: {parsed['relations']}")
        print(f"Features: {parsed['features']}")

        # Convert to graph
        graph = parser.create_dependency_graph(parsed)
        print(f"Graph nodes: {graph.num_nodes}, edges: {graph.edge_index.shape[1]}")
