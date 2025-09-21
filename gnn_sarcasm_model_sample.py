
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
from transformers import AutoModel, AutoTokenizer
import numpy as np
from typing import List, Dict, Tuple, Optional

class KnowledgeAugmentedGNNSarcasmDetector(nn.Module):
    def __init__(self, config: Dict):
        super(KnowledgeAugmentedGNNSarcasmDetector, self).__init__()

        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Transformer encoder for text representation
        self.transformer_model = config['model']['transformer_model']
        self.transformer = AutoModel.from_pretrained(self.transformer_model)
        self.transformer_dim = config['model']['hidden_size']

        # Graph Neural Network components
        self.gnn_hidden_size = config['graph']['gnn_hidden_size']
        self.num_gnn_layers = config['graph']['num_gnn_layers']
        self.gnn_type = config['graph']['gnn_type']

        # Initialize GNN layers
        self._build_gnn_layers()

        # Knowledge fusion layers
        self.knowledge_fusion = nn.Sequential(
            nn.Linear(self.transformer_dim + self.gnn_hidden_size + 768, 512),  # 768 for COMET embeddings
            nn.ReLU(),
            nn.Dropout(config['model']['dropout']),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(config['model']['dropout'])
        )

        # Linguistic features processing
        self.feature_processor = nn.Sequential(
            nn.Linear(15, 64),  # 15 linguistic features
            nn.ReLU(),
            nn.Dropout(config['model']['dropout']),
            nn.Linear(64, 32)
        )

        # Final classification layers
        self.classifier = nn.Sequential(
            nn.Linear(256 + 32, 128),  # Fused features + linguistic features
            nn.ReLU(),
            nn.Dropout(config['model']['dropout']),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(config['model']['dropout']),
            nn.Linear(64, 2)  # Binary classification: sarcastic vs non-sarcastic
        )

        # Attention mechanism for graph pooling
        self.attention_pooling = nn.Sequential(
            nn.Linear(self.gnn_hidden_size, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def _build_gnn_layers(self):
        """Build Graph Neural Network layers"""
        self.gnn_layers = nn.ModuleList()

        # Input dimension for graph nodes (simplified: using hash-based features)
        input_dim = 100  # From dependency parser node features

        if self.gnn_type == 'GAT':
            # Graph Attention Network
            for i in range(self.num_gnn_layers):
                if i == 0:
                    layer = GATConv(
                        input_dim, 
                        self.gnn_hidden_size // self.config['graph']['num_attention_heads'],
                        heads=self.config['graph']['num_attention_heads'],
                        dropout=self.config['model']['dropout']
                    )
                else:
                    layer = GATConv(
                        self.gnn_hidden_size,
                        self.gnn_hidden_size // self.config['graph']['num_attention_heads'],
                        heads=self.config['graph']['num_attention_heads'],
                        dropout=self.config['model']['dropout']
                    )
                self.gnn_layers.append(layer)

        elif self.gnn_type == 'GCN':
            # Graph Convolutional Network
            for i in range(self.num_gnn_layers):
                if i == 0:
                    layer = GCNConv(input_dim, self.gnn_hidden_size)
                else:
                    layer = GCNConv(self.gnn_hidden_size, self.gnn_hidden_size)
                self.gnn_layers.append(layer)

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Encode text using transformer"""
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)

        # Use CLS token representation
        text_representation = outputs.last_hidden_state[:, 0, :]  # [batch_size, hidden_size]

        return text_representation

    def process_graph(self, graph_batch: Batch) -> torch.Tensor:
        """Process dependency graphs using GNN"""
        x, edge_index, batch = graph_batch.x, graph_batch.edge_index, graph_batch.batch

        # Handle empty graphs
        if x.size(0) == 0:
            batch_size = len(torch.unique(batch)) if len(batch) > 0 else 1
            return torch.zeros(batch_size, self.gnn_hidden_size).to(self.device)

        # Apply GNN layers
        for i, layer in enumerate(self.gnn_layers):
            x = layer(x, edge_index)
            if i < len(self.gnn_layers) - 1:  # Don't apply activation after last layer
                x = F.relu(x)
                x = F.dropout(x, training=self.training, p=self.config['model']['dropout'])

        # Graph-level representation using attention pooling
        attention_weights = self.attention_pooling(x)  # [num_nodes, 1]
        attention_weights = torch.softmax(attention_weights, dim=0)

        # Weighted sum of node representations
        graph_representations = []
        for i in range(len(torch.unique(batch))):
            mask = (batch == i)
            if mask.sum() > 0:
                node_reps = x[mask]  # [nodes_in_graph_i, hidden_size]
                node_weights = attention_weights[mask]  # [nodes_in_graph_i, 1]
                graph_rep = (node_reps * node_weights).sum(dim=0)  # [hidden_size]
                graph_representations.append(graph_rep)
            else:
                graph_representations.append(torch.zeros(self.gnn_hidden_size).to(self.device))

        return torch.stack(graph_representations)  # [batch_size, gnn_hidden_size]

    def process_linguistic_features(self, features: torch.Tensor) -> torch.Tensor:
        """Process linguistic features"""
        return self.feature_processor(features)

    def forward(self, 
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                graph_batch: Batch,
                knowledge_embeddings: torch.Tensor,
                linguistic_features: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model"""

        # Text encoding
        text_rep = self.encode_text(input_ids, attention_mask)  # [batch_size, transformer_dim]

        # Graph processing
        graph_rep = self.process_graph(graph_batch)  # [batch_size, gnn_hidden_size]

        # Knowledge integration
        knowledge_rep = knowledge_embeddings  # [batch_size, 768]

        # Concatenate text, graph, and knowledge representations
        fused_rep = torch.cat([text_rep, graph_rep, knowledge_rep], dim=1)
        fused_rep = self.knowledge_fusion(fused_rep)  # [batch_size, 256]

        # Process linguistic features
        ling_rep = self.process_linguistic_features(linguistic_features)  # [batch_size, 32]

        # Final fusion and classification
        final_rep = torch.cat([fused_rep, ling_rep], dim=1)  # [batch_size, 288]
        logits = self.classifier(final_rep)  # [batch_size, 2]

        return logits

    def predict_sarcasm(self, 
                       input_ids: torch.Tensor,
                       attention_mask: torch.Tensor,
                       graph_batch: Batch,
                       knowledge_embeddings: torch.Tensor,
                       linguistic_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict sarcasm with probabilities"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(input_ids, attention_mask, graph_batch, 
                                knowledge_embeddings, linguistic_features)
            probabilities = F.softmax(logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)

        return predictions, probabilities

class SarcasmTrainer:
    def __init__(self, model: KnowledgeAugmentedGNNSarcasmDetector, config: Dict):
        self.model = model
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Move model to device
        self.model.to(self.device)

        # Initialize optimizer and scheduler
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )

        self.criterion = nn.CrossEntropyLoss()

    def train_epoch(self, train_loader) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass
            logits = self.model(
                batch['input_ids'].to(self.device),
                batch['attention_mask'].to(self.device),
                batch['graph_batch'].to(self.device),
                batch['knowledge_embeddings'].to(self.device),
                batch['linguistic_features'].to(self.device)
            )

            # Calculate loss
            labels = batch['labels'].to(self.device)
            loss = self.criterion(logits, labels)

            # Backward pass
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # Update weights
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def evaluate(self, val_loader) -> Tuple[float, float]:
        """Evaluate the model"""
        self.model.eval()
        total_loss = 0.0
        correct_predictions = 0
        total_predictions = 0

        with torch.no_grad():
            for batch in val_loader:
                # Forward pass
                logits = self.model(
                    batch['input_ids'].to(self.device),
                    batch['attention_mask'].to(self.device),
                    batch['graph_batch'].to(self.device),
                    batch['knowledge_embeddings'].to(self.device),
                    batch['linguistic_features'].to(self.device)
                )

                # Calculate loss
                labels = batch['labels'].to(self.device)
                loss = self.criterion(logits, labels)
                total_loss += loss.item()

                # Calculate accuracy
                predictions = torch.argmax(logits, dim=1)
                correct_predictions += (predictions == labels).sum().item()
                total_predictions += labels.size(0)

        avg_loss = total_loss / len(val_loader)
        accuracy = correct_predictions / max(total_predictions, 1)

        return avg_loss, accuracy

# Example usage and testing
if __name__ == "__main__":
    # Configuration
    config = {
        'model': {
            'transformer_model': 'ai4bharat/indic-bert',
            'hidden_size': 768,
            'dropout': 0.1
        },
        'graph': {
            'gnn_type': 'GAT',
            'num_gnn_layers': 3,
            'gnn_hidden_size': 256,
            'num_attention_heads': 8
        }
    }

    # Initialize model
    model = KnowledgeAugmentedGNNSarcasmDetector(config)

    print(f"🎯 Tamil Sarcasm Detection Model Initialized")
    print(f"📊 Model Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"🔧 Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Test with dummy data
    batch_size = 2
    seq_length = 128

    # Dummy inputs
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    knowledge_embeddings = torch.randn(batch_size, 768)
    linguistic_features = torch.randn(batch_size, 15)

    # Dummy graph data
    from torch_geometric.data import Batch, Data
    graphs = []
    for i in range(batch_size):
        num_nodes = torch.randint(5, 15, (1,)).item()
        x = torch.randn(num_nodes, 100)  # Node features
        edge_index = torch.randint(0, num_nodes, (2, num_nodes * 2))  # Random edges
        graphs.append(Data(x=x, edge_index=edge_index))

    graph_batch = Batch.from_data_list(graphs)

    # Forward pass
    with torch.no_grad():
        logits = model(input_ids, attention_mask, graph_batch, 
                      knowledge_embeddings, linguistic_features)

    print(f"\n✅ Model Forward Pass Successful!")
    print(f"📈 Output Shape: {logits.shape}")
    print(f"🎲 Sample Logits: {logits[0].detach().numpy()}")

    # Show model architecture
    print(f"\n🏗️  Model Architecture:")
    print(model)
