# NeuroRunner — App Desktop de IA Evolutiva

Aplicativo desktop em **Python** (`pygame` + `numpy` + `tkinter`) criado para demonstrar como uma **rede neural real** aprende por evolução genética a superar obstáculos usando **raycasts** e apenas duas ações: **pular** e **agachar**.

## Como executar

1. Extraia o arquivo `neuro_runner_app.zip`.
2. Instale o Python 3.10+ (se ainda não tiver).
3. Execute:
   - **Windows:** dê dois cliques em `iniciar_windows.bat` (ou rode `pip install -r requirements.txt` e `python main.py`).
   - **macOS / Linux:** rode `chmod +x iniciar_mac_linux.sh && ./iniciar_mac_linux.sh`.

Ao abrir, o app inicia automaticamente o **servidor local da IA**, a janela separada **Cérebro da IA** e a janela principal do **Editor Sandbox**.

## Como usar na apresentação

- **Montar o mapa:** clique em qualquer obstáculo no inventário inferior (`Espinho ↑`, `Espinho ←`, `Barreira`, `Espinho ↓` ou `Borracha`) para ativar o grid e posicionar na tela. Clique direito remove.
- **Aumentar ou diminuir o mapa:** passe o mouse sobre a **bandeira verde de chegada** para exibir os botões **`+`** e **`−`** (adiciona ou remove blocos e move a linha de chegada). Use as setas `←`/`→` ou o scroll do mouse para rolar o mapa.
- **Treinar a IA:** clique em **Play** (ou `Espaço`). 10 agentes com filtros de cor diferentes entram em sequência (spawn escalonado) usando raycasts reais. A cada geração, os novos agentes herdam do que foi mais longe.
- **Cérebro da IA:** a janela separada atualiza automaticamente ao clicar em **Play** e a cada nova geração, mostrando as entradas (raycasts), camada oculta, pesos e saídas (`PULAR` / `AGACHAR`) da **1ª IA da geração**.
- **Ao cruzar a linha de chegada:** escolha entre:
  - **Testar IA Solo (Editar Terreno):** volta ao sandbox mantendo a IA vencedora para você alterar o mapa e vê-la rodar e se adaptar sozinha (sem novas gerações).
  - **Salvar IA:** grava os pesos da rede neural em `saved_ais/` (pode ser recarregada pelo botão **Carregar IA** no topo).
  - **Voltar ao Sandbox:** retorna ao editor normal.
