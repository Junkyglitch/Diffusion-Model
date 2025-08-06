import torch
import torch.nn as nn
import torch.nn.functional as F 
import matplotlib.pyplot as plt 

T = 1000
beta = torch.linspace(1e-4, 0.02, T)
alpha = 1.0 - beta
alpha_bar = torch.cumprod(alpha, dim=0)

def q_sample(x0, t):
    noise = torch.rand_like(x0)
    sqrt_ab = alpha_bar[t].sqrt().view(-1, 1, 1, 1)
    sqrt_one_minus_ab = (1 - alpha_bar[t]).sqrt().view(-1, 1, 1, 1)
    return sqrt_ab * x0 + sqrt_one_minus_ab * noise

class SimpleDenoiser(nn.Module):
    def __init__ (self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 3, padding=1)

        )

    def forward(self, x, t):
        return self.net(x)
    

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleDenoiser().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

x0 = torch.rand((4, 3, 32, 32)).to(device)

for step in range(100):
    t = torch.randint(0, T, (x0.size(0), ), device = device)
    noisy_img = q_sample(x0, t)
    predicted_noise = model(noisy_img, t)
    loss = F.mse_loss(predicted_noise, noisy_img - alpha_bar[t][:, None, None, None]**0.5 * x0)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    predicted = predicted_noise.mean()
    print(f"Predicted: {predicted} Loss: {loss} step: {step}")
print("Training done!")


def p_sample(x, t):
    predicted_noise = model(x, torch.tensor([t]).to(device))
    coef1 = 1 / alpha[t] ** 0.5
    coef2 = beta[t] / (1 - alpha_bar[t]) ** 0.5
    noise = torch.rand_like(x) if t > 0 else 0
    return coef1 * (x - coef2 * predicted_noise) + noise

@torch.no_grad()
def generate():
    x = torch.randn((1, 3, 32, 32)).to(device)
    for t in reversed(range(T)):
        x = p_sample(x, t)
    return x

generated_img = generate().cpu().squeeze().permute(1, 2, 0)
plt.imshow(generated_img)
plt.axis("off")
plt.show()



