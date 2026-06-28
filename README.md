# Metodologia de Validação Dinâmica do Hydrone J v1 — Procedimento Passo a Passo

Veículo híbrido aéreo-subaquático (HUAUV), ~10,25 kg, quatro motores aéreos e três
propulsores subaquáticos T200 em sistemas independentes. O objetivo da análise foi
verificar, sem ajuste empírico da planta, em que medida o modelo dinâmico 6-GDL
representa o veículo real, e quais grandezas os ensaios de campo permitem de fato
validar. A seguir, o procedimento na ordem em que foi executado, com as decisões
metodológicas e seus limites.

---

## 1. Coleta e tratamento de dados

O veículo opera com **dois autopilotos independentes** — ArduCopter no sistema aéreo e
ArduSub V4.5.1 (`FRAME_CONFIG=4`, três propulsores) no sistema subaquático, em Pixhawks
distintas. A consequência metodológica é direta: cada log enxerga apenas o seu regime, e
o autopilato aéreo perde a fase submersa no cruzamento da superfície. Essa arquitetura é a
origem das lacunas de registro na travessia, e não uma falha de gravação.

Os registros binários foram convertidos para CSV e analisados por estruturas de mensagem:

- **ATT** (10 Hz): ângulos de Euler (roll, pitch, yaw).
- **IMU** (25 Hz): forças específicas (acelerações) e taxas angulares (p, q, r).
- **RCOU**: sinais PWM aos atuadores — usado para auditar o estado ativo/inativo da
  propulsão em cada instante.
- **RATE / PIDR / PIDP**: saídas do controlador de taxa.
- **PARM**: configuração embarcada (ganhos, limites, mistura).
- **BAT**: ausente nos registros — limitação que se mostraria decisiva (Seção 6).

**Segmentação fenomenológica.** Para evitar análise corrompida por sobreposição de
regimes, os dados foram segmentados por estado físico, identificado pelo PWM e pela
aceleração. Um ponto exigiu correção: o instante em que o log subaquático volta a
registrar (t = 207,82 s) **não** é o impacto com a água. É a retomada do registro após
uma **lacuna de 13,5 s** (último dado em 194,32 s); a entrada na água ocorreu dentro da
lacuna e não foi medida. Nesse instante a aceleração é ~1 g, sem o solavanco de impacto
que uma leitura apressada atribuiria a ele. As fases ficam:

| Fase | Janela (s) | Estado |
|---|---|---|
| Aéreo | até 194,32 | voo; propulsão na outra Pixhawk |
| Lacuna de log | 194,32 – 207,82 | sem dado; entrada na água aqui |
| Submerso, sem atuação | 207,82 – 209,92 | propulsores em 1000 µs (desligados) |
| Atuado | a partir de 209,92 | propulsores ativos (controle) |

A distinção entre as duas últimas fases é a base de toda a validação passiva: apenas a
janela 207,82–209,92 s é livre de atuação, condição necessária para testar a dinâmica
passiva.

---

## 2. Princípio de não-ajuste (o que torna a validação não-circular)

Antes de qualquer comparação, fixou-se a regra que governa o resto do procedimento:
**nenhum parâmetro da planta é ajustado aos ensaios contra os quais o modelo será
validado.** Ajustar parâmetros para reproduzir um ensaio e depois declarar o ensaio
"validado" é raciocínio circular — confirma apenas que o ajuste funcionou.

A aplicação desse princípio exigiu uma **auditoria de procedência** de cada parâmetro do
modelo de trabalho anterior. Verificou-se que coeficientes de acoplamento de massa
adicionada e de arrasto rotacional haviam sido *identificados* sobre o transiente
experimental. Esses coeficientes foram **removidos** e substituídos por estimativas a
priori, com a origem de cada parâmetro registrada:

| Grupo | Origem | Exemplos |
|---|---|---|
| Corpo rígido | CAD (SolidWorks) | m = 10,25 kg; Ixx,Iyy,Izz; CoM |
| Hidrostática | CAD (componentes estanques) | V = 7,29·10⁻³ m³; CoB; BGz = 11,11 mm |
| Massa adicionada | geometria (teoria potencial) | Zw = 0,5·ρ·V = 3,64 kg |
| Amortecimento | literatura / geometria | D, Drot (ordem de grandeza) |

A flutuabilidade resultante é **negativa** (Fb/W = 0,71; empuxo de ~71 N contra peso de
~100 N), o regime oposto ao do artigo de referência (positivamente flutuante, ~1,4 kg),
o que invalida a herança direta de parâmetros e justifica a auditoria.

Os dois modelos usados adiante **compartilham esta mesma planta a priori**. Eles diferem
apenas na presença de forçamento externo:

- **Modelo sem distúrbios** — a planta a priori integrada sem qualquer entrada externa.
- **Modelo com distúrbios** — a mesma planta, acrescida de um vetor de distúrbio externo
  τ_ext (Seção 5).

O qualificador "sem/com distúrbios" descreve o forçamento; o princípio de não-ajuste
aplica-se aos **dois**, e é ele — não a ausência de distúrbio — que sustenta a
integridade da validação.

---

## 3. Formulação como Problema de Valor Inicial (PVI)

Uma simulação em malha aberta de um sistema estável, iniciada no equilíbrio e sem
entrada, permanece em zero — produz retas e nenhuma informação. A correção é extrair a
**condição inicial real** do estado, e integrar a resposta livre:

1. No instante de análise t₀, interpolam-se da IMU/ATT os valores reais de ângulo
   (θ₀, φ₀) e de taxa (p₀, q₀).
2. O vetor de estado s = [z, w, φ, p, θ, q]ᵀ parte desse estado inercial real.
3. A EDO 6-GDL restrita é integrada (Runge-Kutta DOP853).

A redução de ordem (omissão de yaw e da sua taxa) tem fundamento físico: roll e pitch
têm restauração metacêntrica via braço BGz acoplado à gravidade e ao empuxo; o yaw é
hidrostaticamente neutro e, sem atuadores na janela passiva, apenas deriva sob atrito —
não contribui para a validação da estabilidade passiva.

**Condição de validade.** A resposta livre do PVI só constitui *validação* onde o sinal
experimental também é livre de forçamento. Essa condição foi verificada pelo RCOU
(propulsores em 1000 µs na janela 207,82–209,92 s), e não assumida.

---

## 4. Validação por regimes e classificação A/B/C

A comparação foi separada por regime, e cada grandeza recebeu uma classificação:
**(A)** validado quantitativamente; **(B)** parcialmente validado (sinal, existência,
ordem de grandeza); **(C)** impossível validar com os dados disponíveis.

**Regime aéreo** (26 s de voo contínuo). O balanço de força vertical foi confirmado: a
força específica média é 9,8–9,9 m/s², a ~0,2–0,6 % de g, com empuxo aerostático
desprezível — **(B)**. A dinâmica de atitude, porém, é de malha fechada: os quatro
rotores atuam roll e pitch via controlador, e a única "entrada" disponível (a saída do
controlador de taxa) é uma função do próprio giroscópio. Usá-la como entrada
independente é circular, e o voo é hover sem manobra comandada (sem excitação
persistente) — **(C)**.

**Regime subaquático passivo** (roll/pitch). Com três propulsores, surge, yaw e heave são
atuados, mas **roll e pitch não são atuados** — passivamente estabilizados. São, portanto,
o alvo limpo da planta. A existência e o sinal da restauração hidrostática, a estabilidade
passiva e o caráter oscilatório subamortecido foram confirmados — **(B)**. A frequência
natural, o amortecimento e a inércia adicionada não foram validados: não há janela de
**decaimento livre** limpa nos logs (o sinal está sempre forçado por distúrbios ou pela
manobra), e o pico espectral observado não é uma medida limpa de ωₙ — **(C)**.

**Regime subaquático atuado** (surge, yaw, heave). Surge e heave não são observáveis (sem
DVL nem sensor de profundidade). Yaw é observável, mas a entrada (empuxo dos T200) não é
conhecida em unidades físicas — a curva PWM→empuxo depende da tensão da bateria (não
logada) e a geometria do mixer não está confirmada — **(C)**.

---

## 5. Modelo com distúrbios (Caixa-Cinza) — hipótese, não validação

Na janela passiva, o **modelo sem distúrbios** prevê que a restauração reconduz o nariz ao
equilíbrio (o pitch sobe de −5,6° para ~0°), enquanto o dado real mostra o nariz
**afundando** de −5,5° para −11°. Para investigar a origem dessa divergência, evoluiu-se
para o **modelo com distúrbios**: a mesma planta a priori, acrescida de um momento de
arfagem externo τ_ext injetado diretamente na EDO,

> (M_RB + M_A) ν̇ + D(ν) ν + g(η) = τ_ext.

O distúrbio dobra a resposta do modelo na direção do real. O seu estatuto, porém, é
explícito: **τ_ext é ajustado ao próprio ensaio, logo é uma hipótese, não uma validação.**
Um distúrbio livre quase sempre absorve o resíduo; o casamento, por si, não isola a
restauração como correta — uma restauração errada poderia ser compensada pelo mesmo
ajuste. O modelo com distúrbios serve para *quantificar a perturbação que faltaria* ao
modelo passivo, e formular a hipótese a ser testada com dado independente — não para
declarar a planta validada.

Apresentam-se, por isso, **os dois lado a lado**: o modelo sem distúrbios como referência
honesta (mostra a divergência real), e o modelo com distúrbios como hipótese rotulada.

---

## 6. Verificação cruzada da linha do tempo

A interpretação física foi conferida contra o RCOU e a aceleração, instante a instante:

- Os propulsores deixam 1000 µs em **209,92 s**; os canais se diferenciam (mixer ativo) em
  **210,42 s**.
- O pico de aceleração (12,6 m/s², 1,28 g) ocorre em **211,1 s**, **coincidente** com a
  ativação dos propulsores — é um evento de **propulsão**, não um impacto hidrodinâmico.
  Não há, em parte alguma da janela, o solavanco de >2 g que justificaria um "splash".
- O fundo do pitch (−11°) ocorre em 210,0 s, junto da ativação dos motores; a
  **recuperação** subsequente do pitch coincide com o mixer ativo — é acionada pelos
  propulsores, não restauração passiva.

Essa verificação delimita a janela passiva a ~2,1 s (207,82–209,92 s) e impede atribuir à
dinâmica passiva o que pertence ao controle ativo.

---

## 7. Conclusões e limitações

**Validado (B):** a hidrostática (Fb/W = 0,71, negativamente flutuante), o balanço de força
vertical no ar, e a estabilidade passiva submersa (sinal e existência da restauração,
caráter oscilatório subamortecido).

**Não validado (C):** a frequência natural, o amortecimento e a inércia adicionada
submersos, e todos os graus atuados (surge, yaw, heave). A causa é de **observabilidade e
excitação**, não de falha do modelo: o modo passivo nunca é excitado de forma livre ou por
entrada conhecida, e os graus atuados carecem de sensor ou de caracterização do atuador.

**Desbloqueio experimental.** As mesmas limitações apontam o ensaio necessário:

1. **Decaimento livre submerso** — perturbar roll/pitch e soltar com propulsores neutros,
   deixando oscilar por ≥ 3–4 períodos: torna ωₙ e ζ mensuráveis e o modelo falsificável.
2. **Caracterização do T200** em bancada (curva PWM→empuxo com tensão) e **logging de BAT**:
   torna a entrada atuada conhecida em unidades físicas.
3. **Sensor de profundidade / posicionamento** (DVL ou acústico): torna heave e surge
   observáveis.
4. **Manobras comandadas** no ar e teste **entrada-saída** no yaw: validam a dinâmica
   rotacional sob excitação conhecida.

A análise, portanto, não força um veredito de validação que os dados não sustentam. Ela
separa com rigor o que os ensaios de campo permitem afirmar do que exige instrumentação
adicional, e essa separação é, ela própria, o resultado defensável.
