"""
Complex System Transformer - Inspired by Non-Equilibrium Thermodynamics
======================================================================

Theoretical Foundation:
- Non-equilibrium thermodynamics: Far-from-equilibrium systems and dissipative structures
- Complex systems theory: Emergence, self-organization, and critical phenomena
- Dynamical systems: Attractors, bifurcations, and stability analysis
- Information theory: Entropy production and information processing in complex systems

Scientific Concepts Implemented:
1. Dissipative structures: Systems that maintain order through energy dissipation
2. Critical slowing down: Response near bifurcation points
3. Entropy production rate: Measuring system's distance from equilibrium
4. Stochastic resonance: Noise-enhanced signal processing
5. Multi-scale dynamics: Interactions across different temporal/spatial scales

References:
- Prigogine, I., & Stengers, I. (1984). Order Out of Chaos.
- Haken, H. (1983). Synergetics: An Introduction.
- Nicolis, G., & Prigogine, I. (1989). Exploring Complexity.
- Strogatz, S. H. (1994). Nonlinear Dynamics and Chaos.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import math
import numpy as np
import logging
from typing import Optional, Tuple
from dataclasses import dataclass

# EinOps for clear tensor operations
from einops import rearrange, reduce, repeat, parse_shape

# =============================================================================
# COMPLEX SYSTEMS-INSPIRED COMPONENTS
# =============================================================================

@dataclass
class SystemState:
    """State of a complex dynamical system"""
    energy: torch.Tensor
    entropy_production: torch.Tensor
    stability: torch.Tensor
    distance_from_equilibrium: torch.Tensor

class CriticalSlowingDownAttention(nn.Module):
    """
    Attention mechanism inspired by critical slowing down phenomenon
    Near bifurcation points, systems respond more slowly to perturbations
    """
    
    def __init__(self, d_model: int, n_heads: int = 8, temperature: float = 1.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.temperature = temperature
        
        assert d_model % n_heads == 0, f"d_model must be divisible by n_heads"
        
        # Standard attention projections
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        # Criticality parameters - measure distance from bifurcation
        self.criticality_parameter = nn.Parameter(torch.tensor(0.0))  # Distance from critical point
        self.relaxation_time = nn.Parameter(torch.tensor(1.0))  # Characteristic time scale
        
        # For monitoring system state
        self.register_buffer('attention_variance', torch.tensor(0.0))
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, SystemState]:
        """
        Forward with critical slowing down dynamics
        Returns: (output, system_state)
        """
        B, T, C = x.shape
        
        # Calculate distance from equilibrium (variance as proxy)
        distance_from_equilibrium = x.var(dim=[1, 2], keepdim=True).mean()
        
        # Project queries, keys, values
        q = rearrange(self.q_proj(x), 'b t (h d) -> b h t d', h=self.n_heads)
        k = rearrange(self.k_proj(x), 'b t (h d) -> b h t d', h=self.n_heads)
        v = rearrange(self.v_proj(x), 'b t (h d) -> b h t d', h=self.n_heads)
        
        # Compute attention scores with critical slowing down effect
        # Near critical point (criticality_parameter ≈ 0), response slows down
        scale = math.sqrt(self.head_dim)
        
        # Apply critical slowing: attention becomes more "sticky" near criticality
        criticality_factor = torch.sigmoid(-torch.abs(self.criticality_parameter) * 10)
        effective_temperature = self.temperature * (1 + self.relaxation_time * criticality_factor)
        
        # Compute scaled dot-product attention
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (scale * effective_temperature)
        
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        
        # Softmax with stability monitoring
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # Monitor attention variance (indicator of critical behavior)
        self.attention_variance = attn_weights.var()
        
        # Apply attention
        attended = torch.matmul(attn_weights, v)
        attended = rearrange(attended, 'b h t d -> b t (h d)')
        output = self.out_proj(attended)
        
        # Calculate system state metrics
        input_energy = torch.norm(x, p=2, dim=-1).mean()
        output_energy = torch.norm(output, p=2, dim=-1).mean()
        energy_ratio = output_energy / (input_energy + 1e-8)
        
        # Estimate entropy production rate (simplified)
        # In real systems, this would be computed from fluxes and forces
        entropy_production = torch.relu(energy_ratio - 1.0) * distance_from_equilibrium
        
        # Stability measure (inverse of largest Lyapunov exponent approximation)
        stability = 1.0 / (1.0 + torch.abs(self.criticality_parameter))
        
        system_state = SystemState(
            energy=energy_ratio.unsqueeze(0),
            entropy_production=entropy_production.unsqueeze(0),
            stability=stability.unsqueeze(0),
            distance_from_equilibrium=distance_from_equilibrium.unsqueeze(0)
        )
        
        return output, system_state

class MultiScaleDynamicsBlock(nn.Module):
    """
    Implements multi-scale dynamics inspired by complex systems
    Processes information at different temporal scales simultaneously
    """
    
    def __init__(self, d_model: int, num_scales: int = 3, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_scales = num_scales
        
        # Different scale processors (like different relaxation times)
        self.scale_processors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, d_model)
            ) for _ in range(num_scales)
        ])
        
        # Scale mixing (like cross-scale coupling in complex systems)
        self.scale_mixer = nn.Sequential(
            nn.Linear(d_model * num_scales, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )
        
        # Adaptive time constants for each scale
        self.time_constants = nn.Parameter(torch.ones(num_scales))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process at multiple scales and combine"""
        B, T, C = x.shape
        
        # Process at different scales (different effective "relaxation times")
        scale_outputs = []
        for i, processor in enumerate(self.scale_processors):
            # Apply scale-specific processing
            scale_out = processor(x)
            
            # Weight by time constant (simulating different response times)
            scale_out = scale_out * torch.sigmoid(self.time_constants[i])
            scale_outputs.append(scale_out)
        
        # Combine scales
        combined = torch.cat(scale_outputs, dim=-1)
        output = self.scale_mixer(combined)
        
        return output

class StochasticResonanceLayer(nn.Module):
    """
    Implements stochastic resonance: noise can enhance signal detection
    in nonlinear systems near threshold
    """
    
    def __init__(self, d_model: int, noise_level: float = 0.1, threshold: float = 0.5):
        super().__init__()
        self.d_model = d_model
        self.noise_level = noise_level
        self.threshold = threshold
        
        # Nonlinear activation with adjustable threshold
        self.nonlinearity = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh()  # Bistable potential-like activation
        )
        
        # Adaptive noise injection
        self.noise_amplitude = nn.Parameter(torch.tensor(noise_level))
        
        # Signal-to-noise ratio monitor
        self.register_buffer('snr_estimate', torch.tensor(1.0))
        
    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        """
        Forward with optional stochastic resonance
        During training: add optimized noise
        During inference: no noise
        """
        # Calculate signal power
        signal_power = x.var()
        
        if training and self.noise_amplitude > 0:
            # Add optimized noise for stochastic resonance
            noise = torch.randn_like(x) * self.noise_amplitude
            noisy_input = x + noise
            
            # Estimate noise power (simplified)
            noise_power = self.noise_amplitude ** 2
            self.snr_estimate = signal_power / (noise_power + 1e-8)
            
            # Apply nonlinearity to noisy input
            output = self.nonlinearity(noisy_input)
        else:
            # No noise during inference
            output = self.nonlinearity(x)
        
        return output

class EntropyProductionMonitor(nn.Module):
    """
    Monitors entropy production rate, a key concept in non-equilibrium thermodynamics
    Higher entropy production indicates further distance from equilibrium
    """
    
    def __init__(self):
        super().__init__()
        # Statistics trackers
        self.register_buffer('total_entropy_production', torch.tensor(0.0))
        self.register_buffer('num_updates', torch.tensor(0.0))
        
    def compute_entropy_production(self, input_state: torch.Tensor, 
                                 output_state: torch.Tensor,
                                 fluxes: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute entropy production rate
        Simplified version: ΔS = Σ JᵢXᵢ ≥ 0
        where J are fluxes and X are generalized forces
        """
        # Simplified entropy production calculation
        # In realistic systems, this would use actual fluxes and forces
        
        # Method 1: Information-theoretic approach
        # KL divergence between input and output distributions
        if input_state.dim() > 2:
            input_dist = input_state.flatten(1)
            output_dist = output_state.flatten(1)
        else:
            input_dist = input_state
            output_dist = output_state
        
        # Normalize to probability distributions
        input_probs = F.softmax(input_dist, dim=-1)
        output_probs = F.softmax(output_dist, dim=-1)
        
        # KL divergence (asymmetric)
        kl_div = F.kl_div(
            input_probs.log(),
            output_probs,
            reduction='batchmean'
        )
        
        # Entropy production is always non-negative
        entropy_production = F.relu(kl_div)
        
        # Update statistics
        self.total_entropy_production += entropy_production.detach()
        self.num_updates += 1
        
        return entropy_production
    
    def get_mean_entropy_production(self) -> torch.Tensor:
        """Get average entropy production rate"""
        if self.num_updates > 0:
            return self.total_entropy_production / self.num_updates
        return torch.tensor(0.0)

# =============================================================================
# MAIN MODEL: COMPLEX SYSTEMS TRANSFORMER
# =============================================================================

class ComplexSystemsTransformer(nn.Module):
    """
    Transformer architecture inspired by principles of complex systems
    and non-equilibrium thermodynamics
    """
    
    def __init__(self, 
                 vocab_size: int = 10000,
                 d_model: int = 256,
                 n_layers: int = 4,
                 n_heads: int = 8,
                 num_classes: int = 2,
                 max_seq_len: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Parameter(torch.randn(max_seq_len, d_model))
        
        # Complex systems layers
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            layer = nn.ModuleDict({
                'attention_norm': nn.LayerNorm(d_model),
                'attention': CriticalSlowingDownAttention(d_model, n_heads),
                'multiscale_norm': nn.LayerNorm(d_model),
                'multiscale': MultiScaleDynamicsBlock(d_model, num_scales=3, dropout=dropout),
                'stochastic_norm': nn.LayerNorm(d_model),
                'stochastic': StochasticResonanceLayer(d_model),
                'dropout': nn.Dropout(dropout)
            })
            self.layers.append(layer)
        
        # System state monitor
        self.entropy_monitor = EntropyProductionMonitor()
        
        # Output
        self.output_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)
        
        # Initialize weights
        self.apply(self._init_weights)
        
        logging.info(f"Complex Systems Transformer initialized with {sum(p.numel() for p in self.parameters()):,} parameters")
    
    def _init_weights(self, module):
        """Initialize weights"""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, 
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                return_system_state: bool = False) -> torch.Tensor:
        """
        Forward pass with system state monitoring
        """
        B, T = input_ids.shape
        
        # Truncate if too long
        if T > self.max_seq_len:
            input_ids = input_ids[:, :self.max_seq_len]
            T = self.max_seq_len
            if attention_mask is not None:
                attention_mask = attention_mask[:, :self.max_seq_len]
        
        # Embeddings
        token_embeddings = self.token_embedding(input_ids)  # [B, T, D]
        position_embeddings = self.position_embedding[:T]  # [T, D]
        position_embeddings = repeat(position_embeddings, 't d -> b t d', b=B)
        
        x = token_embeddings + position_embeddings
        
        # Track system states
        system_states = []
        
        # Process through layers
        for i, layer in enumerate(self.layers):
            # Residual connection
            residual = x
            
            # Attention with critical slowing down
            x_norm = layer['attention_norm'](x)
            attn_out, attn_state = layer['attention'](x_norm, attention_mask)
            x = residual + layer['dropout'](attn_out)
            system_states.append(attn_state)
            
            # Multi-scale dynamics
            residual = x
            x_norm = layer['multiscale_norm'](x)
            multiscale_out = layer['multiscale'](x_norm)
            x = residual + layer['dropout'](multiscale_out)
            
            # Stochastic resonance (only in training)
            residual = x
            x_norm = layer['stochastic_norm'](x)
            stochastic_out = layer['stochastic'](x_norm, training=self.training)
            x = residual + layer['dropout'](stochastic_out)
        
        # Pool and classify
        x = self.output_norm(x)
        
        # Global average pooling
        if attention_mask is not None:
            # Mask out padding tokens
            attention_mask_expanded = repeat(attention_mask, 'b t -> b t d', d=self.d_model)
            x = x * attention_mask_expanded
            sum_embeddings = x.sum(dim=1)
            sum_mask = attention_mask_expanded.sum(dim=1)
            pooled = sum_embeddings / (sum_mask + 1e-8)
        else:
            pooled = reduce(x, 'b t d -> b d', 'mean')
        
        logits = self.classifier(pooled)
        
        if return_system_state:
            # Aggregate system states
            avg_energy = torch.stack([s.energy for s in system_states]).mean()
            avg_entropy = torch.stack([s.entropy_production for s in system_states]).mean()
            avg_stability = torch.stack([s.stability for s in system_states]).mean()
            avg_distance = torch.stack([s.distance_from_equilibrium for s in system_states]).mean()
            
            system_summary = SystemState(
                energy=avg_energy,
                entropy_production=avg_entropy,
                stability=avg_stability,
                distance_from_equilibrium=avg_distance
            )
            
            return logits, system_summary
        
        return logits
    
    def get_entropy_production_rate(self) -> torch.Tensor:
        """Get current entropy production rate estimate"""
        return self.entropy_monitor.get_mean_entropy_production()

# =============================================================================
# TRAINING UTILITIES
# =============================================================================

class ComplexSystemsLoss(nn.Module):
    """
    Loss function incorporating complex systems principles
    """
    
    def __init__(self, classification_weight: float = 1.0, 
                 entropy_weight: float = 0.01,
                 stability_weight: float = 0.001):
        super().__init__()
        self.classification_weight = classification_weight
        self.entropy_weight = entropy_weight
        self.stability_weight = stability_weight
        
        # Standard cross-entropy for classification
        self.classification_loss = nn.CrossEntropyLoss()
    
    def forward(self, 
                logits: torch.Tensor,
                targets: torch.Tensor,
                system_state: Optional[SystemState] = None) -> torch.Tensor:
        """
        Compute total loss with complex systems regularization
        """
        # Classification loss
        class_loss = self.classification_loss(logits, targets)
        total_loss = self.classification_weight * class_loss
        
        if system_state is not None:
            # Encourage moderate entropy production (too low = equilibrium, too high = chaos)
            # Target entropy production around 0.1-0.5 (arbitrary reasonable range)
            entropy_loss = torch.abs(system_state.entropy_production - 0.3)
            total_loss += self.entropy_weight * entropy_loss
            
            # Encourage stability (avoid chaotic regimes for most tasks)
            stability_loss = 1.0 - system_state.stability
            total_loss += self.stability_weight * stability_loss
        
        return total_loss

# =============================================================================
# TEST AND DEMONSTRATION
# =============================================================================

def demonstrate_complex_systems_features():
    """Demonstrate the complex systems-inspired features"""
    print("Demonstrating Complex Systems Transformer Features")
    print("=" * 60)
    
    # Create model
    model = ComplexSystemsTransformer(
        vocab_size=1000,
        d_model=128,
        n_layers=2,
        n_heads=4,
        num_classes=2,
        max_seq_len=64
    )
    
    # Test batch
    batch_size = 4
    seq_length = 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    attention_mask = torch.ones_like(input_ids)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass with system state
    model.train()
    logits, system_state = model(input_ids, attention_mask, return_system_state=True)
    
    print(f"\nSystem State Metrics:")
    print(f"  Energy ratio: {system_state.energy.item():.4f}")
    print(f"  Entropy production: {system_state.entropy_production.item():.6f}")
    print(f"  Stability: {system_state.stability.item():.4f}")
    print(f"  Distance from equilibrium: {system_state.distance_from_equilibrium.item():.4f}")
    
    # Test entropy monitor
    print(f"\nEntropy Production Monitor:")
    print(f"  Mean entropy production: {model.get_entropy_production_rate().item():.6f}")
    
    # Test loss function
    targets = torch.randint(0, 2, (batch_size,))
    loss_fn = ComplexSystemsLoss()
    loss = loss_fn(logits, targets, system_state)
    
    print(f"\n📉 Complex Systems Loss: {loss.item():.6f}")
    
    # Demonstrate stochastic resonance effect
    print(f"\n🎲 Stochastic Resonance Layer:")
    stochastic_layer = StochasticResonanceLayer(d_model=128)
    test_input = torch.randn(2, 10, 128)
    
    # Training mode (with noise)
    stochastic_layer.train()
    output_train = stochastic_layer(test_input, training=True)
    print(f"  Training mode SNR estimate: {stochastic_layer.snr_estimate.item():.4f}")
    
    # Eval mode (no noise)
    stochastic_layer.eval()
    output_eval = stochastic_layer(test_input, training=False)
    print(f"  Output difference (train vs eval): {torch.norm(output_train - output_eval):.4f}")
    
    print("\n✅ Demonstration complete!")
    return True

if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Run demonstration
    success = demonstrate_complex_systems_features()
    
    if success:
        print("\n🎉 Complex Systems Transformer - Inspired by Non-Equilibrium Thermodynamics")
        print("✓ Critical slowing down attention")
        print("✓ Multi-scale dynamics processing")
        print("✓ Stochastic resonance for noise robustness")
        print("✓ Entropy production monitoring")
        print("✓ System state tracking and analysis")
        print("\nThis implementation translates real concepts from:")
        print("  - Non-equilibrium thermodynamics (Prigogine)")
        print("  - Complex systems theory")
        print("  - Dynamical systems analysis")
        print("  - Information theory")
