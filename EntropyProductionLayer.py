import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

class DissipativeTransformerBlock(nn.Module):
    """
    Transformer block inspired by Prigogine's dissipative structures.
    Incorporates irreversible processes, nonlinear feedback, and entropy production.
    """
    
    def __init__(self,
                 d_model: int,
                 nhead: int = 8,
                 dim_feedforward: int = 2048,
                 autocatalytic_strength: float = 0.1,
                 entropy_production_weight: float = 0.01):
        super().__init__()
        
        self.d_model = d_model
        self.autocatalytic_strength = autocatalytic_strength
        self.entropy_weight = entropy_production_weight
        
        # Standard attention (represents molecular interactions)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        
        # Nonlinear autocatalytic term (A + 2X → 3X type behavior)
        self.autocatalytic = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, d_model)
        )
        
        # Cross-catalytic coupling (X ↔ Y interactions)
        self.cross_catalytic = nn.Linear(d_model, d_model)
        
        # Entropy production monitor
        self.entropy_layer = EntropyProductionLayer(d_model)
        
        # Diffusion term (spatial/temporal smoothing)
        self.diffusion = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        
        # Bifurcation parameter (learnable threshold)
        self.bifurcation_threshold = nn.Parameter(torch.tensor(1.0))
        
        # Layer norms for stability
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
    def calculate_entropy_production(self, x: torch.Tensor, x_next: torch.Tensor) -> torch.Tensor:
        """
        Calculate entropy production rate P = Σ J·X
        
        For chemical-like reactions in feature space:
        J = flux of information (gradient of transformation)
        X = generalized force (deviation from equilibrium)
        """
        # Generalized force: deviation from reference state
        X = x - x.mean(dim=-1, keepdim=True)
        
        # Flux: rate of change
        J = x_next - x
        
        # Entropy production: P = Σ J·X (scalar product)
        P = torch.sum(J * X, dim=-1).mean()
        
        return P
    
    def autocatalytic_reaction(self, x: torch.Tensor) -> torch.Tensor:
        """
        Implements nonlinear autocatalytic reaction:
        dX/dt = k * A * X^2 type behavior in feature space
        """
        # Square term for nonlinearity (X^2 component)
        x_squared = x ** 2
        
        # Catalytic activation
        activated = torch.sigmoid(self.autocatalytic(x_squared))
        
        # Autocatalytic growth: X_new = X + α * X^2 * activated
        x_new = x + self.autocatalytic_strength * x_squared * activated
        
        return x_new
    
    def cross_catalytic_coupling(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Implements cross-catalysis: X produces Y, Y produces X
        Like: 2X + Y → 3X and B + X → Y + D
        """
        # Split features into two "chemical species"
        half_dim = self.d_model // 2
        X = x[..., :half_dim]
        Y = x[..., half_dim:]
        
        # Cross-catalytic reactions
        dX = torch.sigmoid(self.cross_catalytic(Y)) * X
        dY = torch.sigmoid(self.cross_catalytic(X)) * Y
        
        # Update with conservation constraints
        X_new = X + 0.1 * (dX - X * Y.mean(dim=-1, keepdim=True))
        Y_new = Y + 0.1 * (dY - Y * X.mean(dim=-1, keepdim=True))
        
        # Recombine
        x_new = torch.cat([X_new, Y_new], dim=-1)
        
        return x_new, (dX.mean(), dY.mean())
    
    def check_bifurcation(self, x: torch.Tensor) -> bool:
        """
        Check if system passes bifurcation threshold.
        Similar to B > 1 + A² condition in Brusselator.
        """
        # Calculate "concentration" variance
        variance = x.var(dim=-1).mean()
        
        # Bifurcation condition
        return variance > self.bifurcation_threshold
    
    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None):
        """
        Forward pass with dissipative structure dynamics.
        """
        batch_size, seq_len, _ = src.shape
        
        # 1. Self-attention (molecular interactions)
        attn_out, _ = self.self_attn(src, src, src, attn_mask=src_mask)
        src = self.norm1(src + attn_out)
        
        # 2. Check for bifurcation point
        if self.check_bifurcation(src):
            # System far from equilibrium - enable complex dynamics
            
            # 3. Autocatalytic amplification (fluctuation amplification)
            autocat_out = self.autocatalytic_reaction(src)
            src = self.norm2(src + autocat_out)
            
            # 4. Cross-catalytic coupling (emergent patterns)
            cross_out, reaction_rates = self.cross_catalytic_coupling(src)
            src = self.norm3(src + cross_out)
            
            # 5. Diffusion (spatial coupling)
            src_reshaped = src.transpose(1, 2)  # [batch, d_model, seq_len]
            diffused = self.diffusion(src_reshaped).transpose(1, 2)
            src = src + 0.1 * diffused
            
        else:
            # Near equilibrium - linear response regime
            src = self.norm2(src + 0.1 * self.autocatalytic(src))
        
        # 6. Calculate entropy production
        if self.training:
            entropy_production = self.calculate_entropy_production(src, src.detach())
            self.entropy_production = entropy_production
        
        return src


class EntropyProductionLayer(nn.Module):
    """
    Monitors and regulates entropy production in the network.
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        
        # Entropy production tracking
        self.register_buffer('cumulative_entropy', torch.tensor(0.0))
        self.entropy_history = []
        
    def forward(self, x: torch.Tensor, x_prev: torch.Tensor) -> torch.Tensor:
        """
        Calculate entropy production rate between two states.
        """
        # Generalized forces (gradients in feature space)
        forces = x - x_prev
        
        # Fluxes (changes normalized)
        fluxes = F.normalize(forces, p=2, dim=-1)
        
        # Entropy production: P = Σ flux · force
        entropy_prod = torch.sum(fluxes * forces, dim=-1).mean()
        
        # Update cumulative entropy
        self.cumulative_entropy += entropy_prod.detach()
        self.entropy_history.append(entropy_prod.detach().item())
        
        return entropy_prod


class ChemicalReactionNetwork(nn.Module):
    """
    Implements Brusselator-like chemical reactions in feature space.
    """
    def __init__(self, feature_dim: int):
        super().__init__()
        
        # Reaction parameters (learnable)
        self.A = nn.Parameter(torch.randn(feature_dim))
        self.B = nn.Parameter(torch.randn(feature_dim))
        
        # Reaction rates
        self.k1 = nn.Parameter(torch.tensor(1.0))
        self.k2 = nn.Parameter(torch.tensor(1.0))
        self.k3 = nn.Parameter(torch.tensor(1.0))
        self.k4 = nn.Parameter(torch.tensor(1.0))
        
    def forward(self, X: torch.Tensor, Y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Brusselator reactions:
        1. A → X
        2. B + X → Y + D
        3. 2X + Y → 3X
        4. X → E
        """
        batch_size = X.shape[0]
        
        # Expand parameters for batch processing
        A_expanded = self.A.unsqueeze(0).expand(batch_size, -1)
        B_expanded = self.B.unsqueeze(0).expand(batch_size, -1)
        
        # Reaction rates
        dX = (self.k1 * A_expanded + 
              self.k3 * (X ** 2) * Y - 
              self.k2 * B_expanded * X - 
              self.k4 * X)
        
        dY = (self.k2 * B_expanded * X - 
              self.k3 * (X ** 2) * Y)
        
        return dX, dY
