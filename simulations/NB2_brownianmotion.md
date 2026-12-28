# NB 2: Brownian motion

```python
import numpy as np
import matplotlib.pyplot as plt
```

```{warning}
Vergeet niet naar main te gaan, te pullen, een nieuwe branch te maken vanaf main en daarin verder te werken!
```


## Recap en uitbreiding

Je hebt al gezien hoe je een botsend deeltjesmodel maakt. Je startte toen met 1 of 2 deeltjes en kan dit uitbreiden naar ~100 deeltjes. Daarbij is het logisch om gebruik te maken van classes.

Voor het maken van een simulatie van gasmoleculen in een gesloten volume zal je logischerwijs de volgende stappen doorlopen:
1. bepalen van initiële condities
2. definiëren van de deeltjes
3. definiëren van volume met randvoorwaarden
4. simulaties bestaande uit:
    - bepaling van positie van deeltjes
    - controleren op onderlinge botsingen 
    - controleren op botsingen met wanden
    - aanpassen van eigenschappen zoals totaal volume of temperatuur
    - opslaan van gegevens
    
```{note}
Alhoewel het interessant is om steeds een animatie te maken van de beweging van de deeltjes, vraagt dit veel rekentijd. Je kan ook regelmatig een plot maken om te controleren of het programma werkt zoals je verwacht.
```


### De initiële condities

In onze simulatie gaan we uit van een aantal aannames. Bij deze aannames wil je dat de simulatie een voorspellende waarde heeft voor een reëel systeem, maar ook dat de benodigde rekenkracht voor het uitvoeren van de simulatie op te brengen is. We kiezen daarom voor de volgende condities:

- Onze model heeft een beperkt en constant aantal deeltjes.
- We maken gebruik van een 2D simulatie.
- De deeltjes voelen geen onderlinge kracht en ondergaan alleen elastische botsingen.
- (tijdens simuleren) De tijdstap is voldoende klein. (d.w.z. de afgelegde weg $v_0*dt$ is klein in vergelijking met de diameter van de deeltjes, zodat we geen botsingen missen)

Hieronder geven we een aantal constanten voor onze code. Om de simulatie straks te kunnen interpreteren, vergelijken we deze eerst met een realistische situatie:

```{exercise} Lucht in een fietsband
:label: ex-recap-1

Als model gaan we uit van een deel van het volume van een fietsband die onder een druk van 10 bar staat. Laat zien dat het gemiddelde volume $V_{molecuul}$ ongeveer overeenkomt met een kubus met ribben van $1.6 \; \mathrm{nm}$ is. Het antwoord gebruik je zo direct in de code hieronder. 
```

```{solution} ex-recap-1
Met de ideale gaswet geldt voor het gemiddelde volume per molecuul: $V_{\text{molecuul}} = \frac{k_B \cdot T}{p}$. Bij een druk van $10\text{ bar}$ ($1{,}0 \times 10^6\text{ Pa}$), de Boltzmannconstante $k_B \approx 1{,}381 \times 10^{-23}\text{ J/K}$ en kamertemperatuur ($T \approx 293\text{ K}$) is dit volume ongeveer $4{,}05 \times 10^{-27}\text{ m}^3$. De derdemachtswortel hiervan geeft een kubus met ribben van $\sqrt[3]{4{,}05 \times 10^{-27}\text{ m}^3} \approx 1{,}59 \times 10^{-9}\text{ m}$, wat neerkomt op ongeveer $1{,}6\text{ nm}$
```

De simulatie die we gaan maken bevat maar twee dimensies. We kunnen het oppervlak per deeltje in deze simulatie daarom kiezen als het zojuist berekende $V_\text{molecuul}^{2/3}$.

Voor de gemiddelde snelheid, $v$, van een molecuul geldt dat

$$
    \frac{1}{2}m\left< v^2\right> = \frac{f}{2} k_B T.
$$

Hierbij is $m$ de massa van het deeltje, $f$ het aantal dimensies, $k_B$ de constante van Boltzmann en $T$ de temperatuur.

```{exercise} Snelheid van een gasmolecuul
:label: ex-recap-2
Laat zien dat de snelheid van een gasmolecuul bij kamertemperatuur in twee dimensies ongeveer $4\cdot 10^2 \, \mathrm{m/s}$ is.
Ook deze heb je hierna nodig.
```

```{solution} ex-recap-2
Voor twee dimensies geldt $f = 2$, waardoor vergelijking (1) vereenvoudigt tot $\frac{1}{2} m \langle v^2 \rangle = k_B T$, en dus $v_{\text{rms}} = \sqrt{\langle v^2 \rangle} = \sqrt{\frac{2 k_B T}{m}}$. Lucht bestaat grotendeels uit stikstofmoleculen ($\text{N}_2$) met een molecuulmassa van $m \approx 28\text{ u} \approx 4{,}65 \times 10^{-26}\text{ kg}$. Bij kamertemperatuur ($T \approx 293\text{ K}$) en $k_B \approx 1{,}381 \times 10^{-23}\text{ J/K}$ volgt hieruit een snelheid van $v = \sqrt{\frac{2 \cdot 1{,}381 \times 10^{-23} \cdot 293}{4{,}65 \times 10^{-26}}} \approx 4{,}17 \times 10^2\text{ m/s}$, wat inderdaad in de orde van $4 \cdot 10^2\text{ m/s}$ ligt
```

```{exercise} Radius
:label: ex-recap-3
In de python cell hieronder staan enkele waarden gegeven. Het aantal deeltjes $N=40$ is beperkt, dit om de rekentijd van het model te beperken. 
```

```{solution} ex-recap-3
Met $N = 40$ deeltjes is de radius klein genoeg gekozen zodat deeltjes elkaar bij het begin niet overlappen, maar groot genoeg om in de simulatie toch geregeld tegen elkaar aan te botsen zonder de rekentijd te groot te maken.  
```

```{exercise} DT
:label: ex-recap-4
Bekijk de waarde van `DT`. Hoe zorgt deze waaarde ervoor dat het onwaarschijnlijk is dat een botsing gemist wordt? Zet in het groene commentaar bij elke constante in welk eenheid deze wordt weergegeven.
```

Onze simulatie modelleert dus een klein systeem zonder rekening te houden met de kracht tussen de luchtmoleculen. Je zult zien dat we toch al behoorlijk wat van de processor vragen om deze berekeningen te doen. Om een meer realistische modelsimulatie te maken is daarom een serieuze uitdaging, die veel wiskunde en programmeerervaring vraagt. Op dit ogenblik wordt dit bijvoorbeeld gevraagd bij een van de eerste opdrachten van het vak 'Computational Physics' van de master Applied Physics. 

```python tags=["NB2_init"] editable=true slideshow={"slide_type": ""}
BOX_SIZE_0 = 10          # Hoogte en lengte startvolume in 1 nm
N = 40                   # Aantal deeltjes in aantal
V_0 = 1                  # Startsnelheid van deeltjes in 4e2 m/s
RADIUS = 0.3             # Straal van moleculen in 1 nm
DT = 0.1 * RADIUS / V_0  # Tijdstap om geen botsing te missen in 2.5e-12 s
```

### Particle class
Ons `ParticleClass` definieert van een deeltje de massa $m$, snelheid $v$, positie $r$, en straal $R$. De positie moet per tijdstap bepaald worden. 

Nieuw aan `ParticleClass` zijn twee properties, nl. `momentum` en `kin_energy`. Een property is eigenlijk een variabele die samenhangt met de waarde van andere variabelen binnen de klasse. Om de interne consistentie te bewaren moet je de juiste waarde van deze variabele dus telkens afleiden en dat doe je met een functie. Zo geeft `kin_energy` de kinetische energie terug van het deeltje door die af te leiden van de variabelen `m` en `v`.

Buiten `ParticleClass` voegen we twee functies toe, die je ook al hebt gezien. De eerste heet `collide_detection` en detecteert of twee deeltjes onderling overlappen en dus botsen. De tweede heet `particle_collision` en berekent de nieuwe snelheden van de twee deeltjes ten gevolge van hun botsing.

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
# Maken van de class
class ParticleClass:
    def __init__(self, m, v, r, R):
        """ maakt een deeltje (constructor) """
        self.m = m                         
        self.v = np.array(v, dtype=float)  
        self.r = np.array(r, dtype=float)  
        self.R = R

    def update_position(self):
        """ verandert positie voor één tijdstap """
        self.r += self.v * DT 
            
    @property
    def momentum(self):
        return self.m * self.v
    
    @property
    def kin_energy(self):
        return 1/2 * self.m * np.dot(self.v, self.v)
    
def collide_detection(p1: ParticleClass, p2: ParticleClass) -> bool:
    """ Geeft TRUE als de deeltjes overlappen """
    dx = p1.r[0]-p2.r[0]
    dy = p1.r[1]-p2.r[1]
    rr = p1.R + p2.R
    return  dx**2+dy**2 < rr**2 
    #Note: np.linalg.norm(p1.r - p2.r) < (p1.R + p2.R) had ook gekund, maar is veel langzamer. Controleer zelf!

def particle_collision(p1: ParticleClass, p2: ParticleClass):
    """ past snelheden aan uitgaande van overlap """
    m1, m2 = p1.m, p2.m
    delta_r = p1.r - p2.r
    delta_v = p1.v - p2.v
    dot_product = np.dot(delta_r, delta_v)

    # Als deeltjes van elkaar weg bewegen dan geen botsing
    if dot_product >= 0: # '='-teken voorkomt ook problemen als delta_r == \vec{0}
        return
        
    distance_squared = np.dot(delta_r, delta_r) 
    # Botsing oplossen volgens elastische botsing in 2D
    p1.v -= 2 * m2 / (m1 + m2) * dot_product / distance_squared * delta_r
    p2.v += 2 * m1 / (m1 + m2) * dot_product / distance_squared * delta_r
```

### Volume en randvoorwaarden

Voor het volume maken we gebruik van het oppervlak van een `pyplot`, net zoals we dat in de vorige werkbladen gedaan hebben. Daar is op dit ogenblik niets anders voor nodig dan een functie die de deeltjes laat botsen met de wanden.

Je hebt hiervoor al een voorbeeld van gezien, maar hieronder gebruiken we een andere vorm. Als je code ontwikkelt is het zaak om regelmatig en structureel te controleren of je code klopt. Het maakt daarbij niet uit of de code door jezelf is gemaakt, door een ander (zoals de docent) is aangeboden of van een generatieve AI komt. Hoe langer je code toevoegt zonder een controle uit te voeren hoe groter de kans is dat je fout op fout stapelt en niet meer kan traceren wat er precies mis is. 

We maken gebruik van een truc die in veel simulaties wordt gebruikt: we maken gebruik van periodieke randvoorwaarden. In dit geval wil dit zeggen dat een deeltje dat botst met de wand aan de ene kant van het volume, aan de andere kant verschijnt met exact dezelfde snelheid. Op deze manier verandert de snelheid van een deeltje niet bij het botsen met de wand en blijven alle behoudswetten gelden. Die behoudswetten kunnen we straks goed controleren.

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
def box_collision(particle: ParticleClass):
    ''' botsing met wanden geeft periodieke randvoorwaarden '''
    for i in range(2):
        if particle.r[i] > BOX_SIZE_0 / 2:
            particle.r[i] -= BOX_SIZE_0 
        elif particle.r[i] < -BOX_SIZE_0 / 2:
            particle.r[i] += BOX_SIZE_0
```

### Maken van de simulatie

Nu dat we alle benodigde functies hebben, kunnen we ze in de juiste structuur zetten om de simulatie uit te voeren.


#### Bepaling positie deeltjes

Eerst moeten we alle deeltjes aanmaken en de startwaardes van hun variabelen invoeren:


```{exercise}
:label: ex-recap-5
Leg uit dat d.m.v. onderstaande code de deeltjes allemaal dezelfde snelheid hebben en uniform verdeeld zijn over de box.
```

```{solution} ex-recap-5
Voor elk deeltje wordt eerst een willekeurige $x$-snelheid tussen $-V_0$ en $V_0$ gekozen, waarna de $y$-snelheid met $\pm\sqrt{V_0^2 - v_x^2}$ zo wordt berekend dat de totale snelheid volgens Pythagoras ($v = \sqrt{v_x^2 + v_y^2}$) altijd gelijk is aan $V_0$ (waarbij [-1, 1] alleen de richting omhoog of omlaag kiest). Daarnaast zorgt np.random.uniform bij pos ervoor dat elk deeltje een willekeurige plek met gelijke kans binnen de box (rekening houdend met de straal RADIUS) krijgt.   
```

```python tags=["NB2_init"] editable=true slideshow={"slide_type": ""}
def create_particles(particles):
    ''' Leegmaken en opnieuw aanmaken van deeltjes '''
    particles.clear
    for i in range(N):
        vx = np.random.uniform(-V_0, V_0)
        vy = np.random.choice([-1, 1]) * np.sqrt(V_0**2 - vx**2)        
        pos = np.random.uniform(-BOX_SIZE_0/2 + RADIUS, BOX_SIZE_0/2 - RADIUS, 2)
        particles.append(ParticleClass(m=1.0, v=[vx, vy], r=pos, R=RADIUS))
```

#### Controleren op onderlinge botsingen

Om de botsingen van alle deeltjes goed te verwerken moeten we controleren welke paren deeltjes met elkaar moeten botsen en deze botsingen één keer uitvoeren. 


```{exercise}
:label: ex-recap-6
Leg uit hoe er in onderstaande code wordt voorkomen dat de botsing tussen twee deeltjes dubbel wordt uitgevoerd.
```

```{solution} ex-recap-6
Door de i+1 wordt elk deeltje j anders. En j is geen i dus het zal niet dubbel worden uitgevoerd.
```

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
def handle_collisions(particles):
    """ alle onderlinge botsingen afhandelen voor deeltjes in lijst """
    num_particles = len(particles)
    for i in range(num_particles):
        for j in range(i+1, num_particles):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])
```

#### Controleren op botsingen met wanden

Voor het bepalen of deeltjes botsen met de wanden maken we gebruik van de functie die we net hebben aangepast.

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
def handle_walls(particles):
    ''' botsing met wanden controleren voor alle deeltjes in volume '''
    for p in particles:
        box_collision(p)
```

#### Integreren in tijdstap

Nu moeten we alle functies op de juiste manier combineren om de simulatie een tijdstap te laten maken:

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
def take_time_step(particles):
    for p in particles:
        p.update_position()
        
    handle_collisions(particles)
    handle_walls(particles)  

```

### Uitvoeren simulatie en tonen resultaat

Zoals aangegeven, kunnen we een animatie maken van de positie en snelheid als functie van de tijd, maar we kunnen ook het eindresultaat tonen en interpreteren:

```python
particles = []
create_particles(particles)
for i in range(100):
    take_time_step(particles)

plt.figure()
plt.xlabel('x')
plt.ylabel('y')
plt.gca().set_aspect('equal')
plt.xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
plt.ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)

for p in particles:
    plt.plot(p.r[0], p.r[1], 'k.', ms=25)
    plt.arrow(p.r[0], p.r[1], p.v[0], p.v[1], 
              head_width=0.05, head_length=0.1, color='red')
plt.show()
```

### Toevoegen animatie

Zoals gezegd: het kost veel meer rekenkracht om een animatie te maken over de tijd. Soms kan het wel helpen om te zien of de simulatie aan alle verwachtingen voldoet. 

```python
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

fig, ax = plt.subplots()
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_aspect('equal')
dot, = ax.plot([], [], 'ro', ms=13);

def init():
    dot.set_data([], [])
    return dot,

def update(frame):
    take_time_step(particles)
    dot.set_data([p.r[0] for p in particles], [p.r[1] for p in particles])
    return dot,

ani = FuncAnimation(fig, update, frames=100, init_func=init, blit=True, interval=50)
HTML(ani.to_jshtml())
```

### Controle code

Om te controleren of onze code werkt passen we nu de code aan.

```{exercise}
:label: ex-recap-7
Voeg aan de simulatie een regel toe die voor elke tijdstap bepaalt wat de totale kinetische energie is voor alle deeltjes en neem deze waarde op in een array die bij elke tijdstap met één element groeit in lengte. Maak vervolgens een plot van de totale kinetische energie als functie van de tijd gedurende een simulatie van 100 tijdstappen.
```

```python tags=["NB2_ex7"]
# plotten van kinetische energie als functie van tijd
import matplotlib.pyplot as plt
import numpy as np

particles = []
energy_tot = np.array([])
create_particles(particles)

for i in range(100):
    take_time_step(particles)
    # Som van de kinetische energie van alle deeltjes in deze stap
    step_energy = sum(0.5 * p.m * np.dot(p.v, p.v) for p in particles)
    energy_tot = np.append(energy_tot, step_energy)

tiden = np.arange(100) * DT 

plt.figure()
plt.plot(tiden, energy_tot)
plt.xlabel("Tijd")
plt.ylabel("Totale kinetische energie")
plt.show()
```

```{exercise} 
:label: ex-recap-8
Als je heel nauwkeurig naar de waarde voor de totale kinetische energie kijkt, dan varieert deze toch. Zoom hiervoor goed in op de as voor de energie. Op welke energieschaal gebeurt dit en is de oorzaak?
```

```{solution} ex-recap-8
De variaties zitten op een schaal van ongeveer $10^{-15}$ (relatief $\sim 10^{-16}$). De oorzaak is de beperkte rekennauwkeurigheid van Python bij het uitrekenen van de nieuwe snelheden na elke botsing, doordat hij met 64 bit getallen werkt die maar tot 17 significante cijfers nauwkeurig kan opslaan.
```

```python
plt.figure()
plt.plot(tiden, energy_tot)
plt.ylim(20 - 1e-13, 20 + 1e-13)  
plt.xlabel("Tijd")
plt.ylabel("Totale kinetische energie")
plt.show()
```

Voor simulaties waarbij de kans op botsingen heel groot is (richting vloeistof), is er een handige methode om de snelheid van je simulatie op te voeren.
In onderstaande code wordt daar een voorbeeld van gegeven.

```{code} python
def handle_collisions(particles):
    ignore_list = []
    for i, p1 in enumerate(particles):
        if p1 in ignore_list:
            continue
        for j, p2 in enumerate(particles):
            if p1 is p2:
                continue                
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])
                ignore_list.append(p2)
```

```{exercise} Controleren van beperkingen 🌶 
:label: ex-recap-10

Leg uit wat deze code precies doet. 

Maak een script waarbij twee deeltjes met dezelfde (absolute) snelheid op een derde deeltje afbewegen en tegelijk zouden botsen.
- Laat zien dat 'slechts' twee deeltjes een interactie met elkaar aan gaan.
- Leg uit waarom dat een acceptabele benadering is wanneer je veel deeltjes botsingen per tijdseenheid hebt.
- Voor wie een uitdaging wil: maak een grafiek met het aantal botsingen per tijdseenheid. Dit om bovenstaande benadering verder te verantwoorden.
```


De functie loopt alle deeltjes p1 af (tenzij ze al in ignore_list staan) en controleert of ze botsen met een ander deeltje p2. Bij een botsing wordt die verwerkt en komt p2 in ignore_list, zodat p2 in de buitenste lus geen nieuwe botsingen meer start en botsingen niet dubbel worden uitgevoerd.

```python
def handle_collisions_approx(particles):
    ignore_list = []
    calls = []
    for i, p1 in enumerate(particles):
        if p1 in ignore_list:
            continue
        for j, p2 in enumerate(particles):
            if p1 is p2:
                continue
            if collide_detection(p1, p2):
                particle_collision(p1, p2)
                ignore_list.append(p2)
                calls.append((i, j))
    return calls

test_particles = [
    ParticleClass(1.0, [ 1.0, 0.0], [-0.5, 0.0], RADIUS),
    ParticleClass(1.0, [ 0.0, 0.0], [ 0.0, 0.0], RADIUS),
    ParticleClass(1.0, [-1.0, 0.0], [ 0.5, 0.0], RADIUS),
]

print("Voor:", [p.v.tolist() for p in test_particles])
calls = handle_collisions_approx(test_particles)
print("Na:  ", [p.v.tolist() for p in test_particles])
print("Botsingen (i, j):", calls)
```

```python
particles = []
create_particles(particles)
botsingen_per_stap = []

for _ in range(100):
    for p in particles:
        p.update_position()

    teller = 0
    for i in range(len(particles)):
        for j in range(i + 1, len(particles)):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])
                teller += 1

    handle_walls(particles)
    botsingen_per_stap.append(teller / DT)

plt.figure()
plt.plot(np.arange(100) * DT, botsingen_per_stap)
plt.xlabel("Tijd")
plt.ylabel("Botsingen per tijdseenheid")
plt.show()
```

````{tip} Nog sneller
Er is een manier om je script nog sneller te maken. 
Die methode gaat wel voorbij aan wat we verwachten van eerstejaars, maar het idee is de moeite waard om te bekijken.
Bij $N$ deeltjes zou je $\frac{N(N-1)}{2}$ mogelijke botsingen moeten bekijken. 
Door gebruik te maken van een ignore list maak je die mogelijk aantal botsingen al een stuk minder.
Maar je zou ook er van uit kunnen gaan dat botsingen slechts plaats vinden met deeltjes die in de buurt zijn.
Als je een grid maakt en elk deeltje in een grid zet, hoeft elk deeltje slechts in de naastgelegen velden te "kijken" of daar een deeltje aanwezig is waarmee een botsing kan plaats vinden.

In onderstaande figuur is dat weergegeven. 
Het lichtrode deeltje heeft potentieel maar negen mogelijke botsingen. 
Dat script kan verder geoptimaliseerd worden door van links naar rechts per grid te lopen, dan hoeven zelfs niet alle velden bekeken te worden.

```{figure} ../figures/grid.png
:width: 50%
```

````


In de volgende notebooks maken we veelal gebruik van numpy functies.
In sommige gevallen is dat sneller, maar lang niet altijd.
Het is good-practice om na te gaan wat sneller is.
Aan de andere kant moet de tekst ook leesbaar blijven...

Als onderdeel om excellent te scoren verwachten we dat je een aantal checks tussendoor doet om code sneller te maken.
In onderstaande testcode, gemaakt door Josh Sleijfer wordt een van die functies getest.
Wat blijkt?
Voor "kleine" vectoren is het sneller om geen gebruik te maken van Numpy maar voor grotere vectoren wel!

```{code} python
import numpy as np
import time

L = 2                # lengte van de vector
repeats = 1_000_000  # aantal herhalingen

rnd_vec1 = np.random.rand(L, repeats)
 
# test numpy dot product
t0 = time.perf_counter()
for vec1 in rnd_vec1.T:
    dot = np.dot(vec1, vec1)
t1 = time.perf_counter()

print(f"Numpy: Time taken for {repeats} dot products of length {L}: {t1 - t0:.4f} seconds")

# test no numpy dot product 
t0 = time.perf_counter()
for vec1 in rnd_vec1.T:
    dot = vec1[0] * vec1[0] + vec1[1] * vec1[1] # + vec1[2] * vec1[2] + vec1[3] * vec1[3] # don't forget to adjust!
t1 = time.perf_counter()

print(f"No Numpy: Time taken for {repeats} dot products of length {L}: {t1 - t0:.4f} seconds")

# test fully vectorized 
t0 = time.perf_counter()
dot = np.sum(rnd_vec1[0] * rnd_vec1[0] + rnd_vec1[1] * rnd_vec1[1])
t1 = time.perf_counter()
print(f"Fully vectorized: Time taken for {repeats} dot products of length {L}: {t1 - t0:.4f} seconds")

```



## Brownian motion

Een van de bekendste voorbeelden van botsende deeltjes in de natuur is Brownian motion.
Fijn gemalen pollen in water lijken te dansen in willekeurige richting.
Dit komt doordat de pollen worden geraakt door watermoleculen die in alle richtingen bewegen.
Omdat de pollen veel zwaarder zijn dan watermoleculen, dus de beweging van de pollen is veel langzamer en minder "intens" dan die van de watermoleculen.
Dit proces van willekeurige beweging door botsingen met kleinere deeltjes wordt Brownian motion genoemd en kunnen we simuleren op basis van ons (premature) botsingsmodel.
Daarbij kunnen we ook gebruik maken van de zojuist geleerde manier van tracking van deeltjes, waarbij we een zowel het zware bolletjes als een enkel deeltje kunnen volgen.

Let op!
We bestuderen hier nog geen thermische effecten, deze opdrachten zijn met name bedoeld om beter te begrijpen hoe het botsingsmodel in elkaar zit.

Voor een theoretische achtergrond over Brownian motion, verwijzen we naar de [Feynman lectures on Physics](https://www.feynmanlectures.caltech.edu/I_41.html).

```{warning}
In dit notebook zitten delen waar ruimte is om code toe te voegen, maar waarbij je denkt... waarom dan?
In een latere opdracht moet je terug naar die cell en de juiste code toevoegen.
```

```python
import numpy as np
import matplotlib.pyplot as plt
```

```python tags=["NB2_init"]
# Maken van de ParticleClass

class ParticleClass:
    # Het maken van het deeltje
    def __init__(self, m, v, r, R, c):
        self.m = m                         
        self.v = np.array(v, dtype=float)  
        self.r = np.array(r, dtype=float)  
        self.R = R  
        self.c = c

    # Het updaten van de positie, eventueel met zwaartekracht
    def update_position(self):
        self.r += self.v * dt #+ 1/2 * a * dt**2  
              
    # Harde wand
    def boxcollision(self):
        if abs(self.r[0]) + self.R > Box_length: 
            self.v[0] = -self.v[0]                                  # Omdraaien van de snelheid
            self.r[0] = np.sign(self.r[0]) * (Box_length - self.R)  # Zet terug net binnen box                 
        if abs(self.r[1]) + self.R > Box_length: 
            self.v[1] = -self.v[1]     
            self.r[1] = np.sign(self.r[1]) * (Box_length - self.R) 
            
    @property
    def momentum(self):
        return self.m * self.v
    
    @property
    def kin_energy(self):
        return 1/2 * self.m * np.dot(self.v, self.v)
```

```python tags=["NB2_init"]
# Aanmaken van de randvoorwaarden en initiele condities
Box_size_0 = 10
Box_length_0 = Box_size_0/2
Box_length = Box_length_0     # De grootte van de box kan wijzigen!

# Particles
dt = 0.1
particles = []
N = 40
v_0 = 1

dt = 0.04

# Aanmaken van deeltjes
for i in range(N-1):
    vx = np.random.uniform(-v_0,v_0)
    vy = np.random.choice([-1, 1])*np.sqrt(v_0**2-vx**2)        
    pos = Box_length_0*np.random.uniform(-1,1,2)
    particles.append(ParticleClass(m=1.0, v=[vx, vy], r = pos, R=.5,c='blue')) 

particles.append(ParticleClass(m=20.0, v=[0, 0], r = [0, 0], R=.5,c='red')) # Zwaar deeltje (pollen) in het midden (r=[0, 0], eenheid: box-lengte), stilstaand (v=[0, 0], eenheid: v_0), massa m=20.0 (relatief t.o.v. m=1.0 van blauwe deeltjes),
#straal R=0.5 (nog gelijk aan de blauwe deeltjes), kleur rood; toegevoegd aan particles zodat N totaal blijft.
```

```{exercise} Brownian motion
:label: ex-brownian-1

Leg uit wat er in de laatste regel van bovenstaande script gebeurt.
Voeg voor deze regel goede metadata toe.
```

```{solution} ex-brownian-1
Zwaar deeltje (pollen) in het midden (r=[0, 0], eenheid: box-lengte), stilstaand (v=[0, 0], eenheid: v_0), massa m=20.0 (relatief t.o.v. m=1.0 van blauwe deeltjes), straal R=0.5 (nog gelijk aan de blauwe deeltjes), kleur rood; toegevoegd aan particles zodat N totaal blijft.
```


Er is een doos vol met deeltjes op willekeurige positie aangemaakt.
We willen kijken waar de deeltjes zijn terechtgekomen.
Hieronder staat dit weergegeven. 



```python
# Inspecteren van beginsituatie
plt.figure()

plt.xlabel('x')
plt.ylabel('y')

plt.xlim(-Box_length_0,Box_length_0)
plt.ylim(-Box_length_0,Box_length_0)


for particle, particle_object in enumerate(particles):
    plt.plot(particle_object.r[0],particle_object.r[1],color=particle_object.c,marker='.')
    plt.arrow(particle_object.r[0],particle_object.r[1], 
               particle_object.v[0],particle_object.v[1], 
               head_width=0.05, head_length=0.1, color='red')
plt.show()

```

```{exercise} 
:label: ex-brownian-2

Er staat ook code met comments ervoor, wat doet deze code? 
Check je antwoord door de comments weg te halen.
Hoe wordt er voor gezorgd dat de snelheid van elk deeltje gelijk is?
```

```{solution} ex-brownian-2
De code tekent rode snelheidsvectoren bij elk deeltje, behalve bij het stilstaande rode deeltje. De blauwe deeltjes hebben allemaal dezelfde snelheid doordat de y-snelheid met Pythagoras uit de x-snelheid wordt gehaald. Het rode deeltje is een uitzondering en begint stil.
```

We gaan nu de functies van de simulatie weer aanroepen:

```python
def collide_detection(p1, p2):
    dx = p1.r[0] - p2.r[0]
    dy = p1.r[1] - p2.r[1]
    rr = p1.R + p2.R
    return dx**2 + dy**2 < rr**2

def particle_collision(p1: ParticleClass, p2: ParticleClass):
    """ past snelheden aan uitgaande van overlap """
    m1, m2 = p1.m, p2.m
    delta_r = p1.r - p2.r
    delta_v = p1.v - p2.v
    dot_product = np.dot(delta_r, delta_v)

    # Als deeltjes van elkaar weg bewegen dan geen botsing
    if dot_product >= 0:  # '='-teken voorkomt ook problemen als delta_r == \vec{0}
        return

    distance_squared = np.dot(delta_r, delta_r)
    # Botsing oplossen volgens elastische botsing in 2D
    p1.v -= 2 * m2 / (m1 + m2) * dot_product / distance_squared * delta_r
    p2.v += 2 * m1 / (m1 + m2) * dot_product / distance_squared * delta_r

def handle_collisions(particles):
    """ alle onderlinge botsingen afhandelen voor deeltjes in lijst """
    num_particles = len(particles)
    for i in range(num_particles):
        for j in range(i + 1, num_particles):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])

```

In onderstaande code geven we de code voor de simulatie en volgen we de positie van het zware deeltje. 

```python
# Tracken van het zware deeltje (N-1) en een licht deeltje (0)
track_heavy_x, track_heavy_y = [], []
track_light_x, track_light_y = [], []

for _ in range(400):
    for p in particles:
        p.update_position()   # Update positie
        p.boxcollision()        # Wandbotsing werkt per deeltje

    handle_collisions(particles)

    track_heavy_x.append(particles[N - 1].r[0])
    track_heavy_y.append(particles[N - 1].r[1])

    track_light_x.append(particles[0].r[0])
    track_light_y.append(particles[0].r[1])

plt.figure(figsize=(6, 6))
plt.plot(track_light_x, track_light_y, 'b-', lw=1.0, alpha=0.75, label='Licht deeltje (0)')
plt.plot(track_heavy_x, track_heavy_y, 'r-', lw=2.0, label='Zwaar deeltje (N-1)')
plt.scatter(track_light_x[0], track_light_y[0], c='cyan', edgecolors='b', s=60, zorder=5, label='Start licht')
plt.scatter(track_heavy_x[0], track_heavy_y[0], c='black', s=70, zorder=5, label='Start zwaar')
plt.xlim(-Box_length_0, Box_length_0)
plt.ylim(-Box_length_0, Box_length_0)
plt.gca().set_aspect('equal')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Trajecten na 400 tijdstappen')
plt.legend()
plt.show()
```

```python editable=true slideshow={"slide_type": ""} tags=["remove-input", "remove-output"]
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

# ---- tracking arrays ----
track_x, track_y = [], []      # zwaar deeltje (particles[N-1])
track_x2, track_y2 = [], []    # licht deeltje (particles[0])
botsingen = []

# ---- figure setup ----
fig, ax = plt.subplots()
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_xlim(-Box_size_0 / 2, Box_size_0 / 2)
ax.set_ylim(-Box_size_0 / 2, Box_size_0 / 2)
ax.set_aspect('equal')

dots, = ax.plot([], [], 'ro', ms=18, label='Overige deeltjes')
heavy_dot, = ax.plot([], [], 'ko', ms=20, label='Zwaar deeltje')
light_dot, = ax.plot([], [], 'bo', ms=18, label='Licht deeltje')

heavy_path, = ax.plot([], [], 'k-', lw=1.2, alpha=0.8)
light_path, = ax.plot([], [], 'b-', lw=1.0, alpha=0.8)
ax.legend(loc='upper right', fontsize=8)

def init():
    dots.set_data([], [])
    heavy_dot.set_data([], [])
    light_dot.set_data([], [])
    heavy_path.set_data([], [])
    light_path.set_data([], [])
    return dots, heavy_dot, light_dot, heavy_path, light_path

def update(frame):
    counter = 0

    for p in particles:
        p.update_position()
        p.boxcollision()

    num_particles = len(particles)
    for i in range(num_particles):
        for j in range(i + 1, num_particles):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])
                counter += 1

    botsingen.append(counter)

    track_x.append(particles[N - 1].r[0])
    track_y.append(particles[N - 1].r[1])
    track_x2.append(particles[0].r[0])
    track_y2.append(particles[0].r[1])

    dots.set_data([p.r[0] for p in particles], [p.r[1] for p in particles])
    heavy_dot.set_data([track_x[-1]], [track_y[-1]])
    light_dot.set_data([track_x2[-1]], [track_y2[-1]])

    heavy_path.set_data(track_x, track_y)
    light_path.set_data(track_x2, track_y2)

    return dots, heavy_dot, light_dot, heavy_path, light_path

ani = FuncAnimation(fig, update, frames=400, init_func=init, blit=True, interval=50)
ani.save("deeltjes.gif", writer="pillow", fps=20)
HTML(ani.to_jshtml())
```

```{exercise} Brownian motion in beeld
:label: ex-brownian-3
- Draai de simulatie een keer en bestudeer de output.
- Voeg zelf een tweede tracking toe van een licht deeltje en verbeter de plot.
- Wat zijn overeenkomsten en verschillen tussen de beweging van de twee deeltjes?
- Wat valt je op als je de simulatie een aantal keer runt?
```

```{solution} ex-brownian-3
c. Beide deeltjes bewegen in dezelfde box en botsen elastisch, maar het lichte deeltje gaat veel kanten op met scherpe knikken terwijl het zware deeltje trager van richting verandert en rustiger beweegt.
d. Elke simulatie is anders omdat de willekeurige beginsituatie en botsingen telkens een ander pad opleveren.
```


We zouden gevoel willen krijgen voor het aantal botsingen dat per tijdseenheid plaatsvindt. 
Elke keer dat er een botsing plaatsvindt, zou de counter met 1 omhoog moeten gaan.
Idealiter wordt het aantal botsingen opgeslagen in een array zodat je het aantal botsingen als functie van de tijd kunt weergeven.

```{exercise}
Pas bovenstaand idee toe in de eerder gemaakte code.
Plot hieronder het aantal botsingen als functie van de tijd.
```

```python
### YOUR CODE HERE ###
import numpy as np
import matplotlib.pyplot as plt


col = []  # aantal botsingen per tijdstap

for step in range(400):
    for p in particles:
        p.update_position()
        p.boxcollision()

    teller = 0
    num_particles = len(particles)
    for i in range(num_particles):
        for j in range(i + 1, num_particles):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])
                teller += 1

    col.append(teller)

col = np.array(col)
tijd = np.arange(len(col)) * dt

plt.figure()
plt.plot(tijd, col / dt)  # botsingen per tijdseenheid
plt.xlabel("Tijd")
plt.ylabel("Botsingen per tijdseenheid")
plt.title("Aantal botsingen per tijdseenheid")
plt.show()
```

```{warning} 🌶 Let op!
:icon: false
De onderstaande opdrachten vallen buiten de stof maar tellen mee als je excellent wilt behalen.
```

In zulke fysica modellen is de afgelegde weg (afstand tussen begin en eindpunt) van belang.
Deze afgelegde weg zegt iets over de snelheid van difussie.
Idealiter bekijken we een histogram.
Maar voor een histogram hebben we veel deeltjes nodig.



```{exercise} Afgelegde weg 🌶
:label: ex-brownian-4

- Maak een simulatie met 361 deeltjes, waarvan 1 zwaar deeltje.
- Houd rekening met de boxgrootte, deze moet mee schalen!
- Maak een histogram van de afgelegde weg voor alle deeltjes. 
- Geef de afgelegde weg van het grote deeltje duidelijk aan.
```


```python
### YOUR CODE HERE ###
import numpy as np
import matplotlib.pyplot as plt


col = []  # aantal botsingen per tijdstap

for step in range(400):
    for p in particles:
        p.update_position()
        p.boxcollision()

    teller = 0
    num_particles = len(particles)
    for i in range(num_particles):
        for j in range(i + 1, num_particles):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])
                teller += 1

    col.append(teller)

col = np.array(col)
tijd = np.arange(len(col)) * dt

plt.figure()
plt.plot(tijd, col / dt)  # botsingen per tijdseenheid
plt.xlabel("Tijd")
plt.ylabel("Botsingen per tijdseenheid")
plt.title("Aantal botsingen per tijdseenheid")
plt.show()
```

```python tags=["NB2_brownian_distance_histogram"] editable=true slideshow={"slide_type": ""}
### YOUR CODE HERE ###
import numpy as np
import matplotlib.pyplot as plt

N_new = 361
scale = np.sqrt(N_new / N)
box_length_new = Box_length_0 * scale
box_size_new = Box_size_0 * scale

# Tijdelijk de boxgrootte aanpassen voor boxcollision()
old_box_length = Box_length
Box_length = box_length_new

# 1. Deeltjes aanmaken (360 licht, 1 zwaar in het midden)
sim_particles = []
for _ in range(N_new - 1):
    vx = np.random.uniform(-v_0, v_0)
    vy = np.random.choice([-1, 1]) * np.sqrt(v_0**2 - vx**2)
    pos = np.random.uniform(-box_length_new + 0.5, box_length_new - 0.5, 2)
    sim_particles.append(ParticleClass(m=1.0, v=[vx, vy], r=pos, R=0.5, c='blue'))

sim_particles.append(ParticleClass(m=20.0, v=[0.0, 0.0], r=[0.0, 0.0], R=0.5, c='red'))

# Beginposities vastleggen
start_positions = np.array([p.r.copy() for p in sim_particles])

# 2. Simulatie draaien
steps = 400
for _ in range(steps):
    for p in sim_particles:
        p.update_position()
        p.boxcollision()

    num_p = len(sim_particles)
    for i in range(num_p):
        for j in range(i + 1, num_p):
            if collide_detection(sim_particles[i], sim_particles[j]):
                particle_collision(sim_particles[i], sim_particles[j])

# 3. Afstand tussen begin- en eindpunt
end_positions = np.array([p.r.copy() for p in sim_particles])
displacements = np.linalg.norm(end_positions - start_positions, axis=1)

heavy_disp = displacements[-1]
light_disp = displacements[:-1]

# 4. Histogram + markering van het zware deeltje
plt.figure(figsize=(8, 5))
plt.hist(light_disp, bins=25, alpha=0.75, color='steelblue', edgecolor='black', label='Lichte deeltjes (360)')
plt.axvline(heavy_disp, color='red', linestyle='--', linewidth=2.5, label=f'Zwaar deeltje: {heavy_disp:.2f}')
plt.xlabel('Afgelegde afstand (begin tot eind)')
plt.ylabel('Aantal deeltjes')
plt.title(f'Histogram afgelegde weg (N={N_new}, box_length={box_length_new:.2f})')
plt.legend()
plt.show()

# Herstel originele box_length
Box_length = old_box_length
```

En nu we toch bezig zijn met twee verschillende deeltjes.... 

We kunnen twee "groepen" van deeltjes aanmaken, elk  met een andere massa. Als we dan de zwaartekracht aan zetten, dan zouden we verwachten dat de lichtere deeltjes boven komen "drijven".

```{exercise} Onderzoek dit vermoeden 🌶
- maak daartoe de box 2x zo hoog als breed
- verdubbel het totaal aantal deeltjes
- zet een artificieel grote zwaartekracht aan
```

```python
### YOUR CODE HERE ###
import numpy as np
import matplotlib.pyplot as plt

# Box: breedte blijft gelijk, hoogte wordt 2x zo groot
box_half_x = Box_length_0
box_half_y = 2.0 * Box_length_0
N_tot = 2 * N
n_light = N_tot // 2
n_heavy = N_tot - n_light

g = 15.0  # kunstmatig grote zwaartekracht (pas aan als het effect te zwak of te heftig is)
R_part = 0.35

# 1. Twee groepen deeltjes aanmaken
sim_particles = []
for _ in range(n_light):
    vx = np.random.uniform(-v_0, v_0)
    vy = np.random.choice([-1, 1]) * np.sqrt(v_0**2 - vx**2)
    pos = [
        np.random.uniform(-box_half_x + R_part, box_half_x - R_part),
        np.random.uniform(-box_half_y + R_part, box_half_y - R_part),
    ]
    sim_particles.append(ParticleClass(m=1.0, v=[vx, vy], r=pos, R=R_part, c='blue'))

for _ in range(n_heavy):
    vx = np.random.uniform(-v_0, v_0)
    vy = np.random.choice([-1, 1]) * np.sqrt(v_0**2 - vx**2)
    pos = [
        np.random.uniform(-box_half_x + R_part, box_half_x - R_part),
        np.random.uniform(-box_half_y + R_part, box_half_y - R_part),
    ]
    sim_particles.append(ParticleClass(m=20.0, v=[vx, vy], r=pos, R=R_part, c='red'))

def wandbotsing_hoog(p):
    if p.r[0] - p.R < -box_half_x:
        p.r[0] = -box_half_x + p.R
        p.v[0] *= -1
    elif p.r[0] + p.R > box_half_x:
        p.r[0] = box_half_x - p.R
        p.v[0] *= -1

    if p.r[1] - p.R < -box_half_y:
        p.r[1] = -box_half_y + p.R
        p.v[1] *= -1
    elif p.r[1] + p.R > box_half_y:
        p.r[1] = box_half_y - p.R
        p.v[1] *= -1

# 2. Simulatie met zwaartekracht
steps = 600
for _ in range(steps):
    for p in sim_particles:
        p.v[1] -= g * dt
        p.update_position()
        wandbotsing_hoog(p)

    num_p = len(sim_particles)
    for i in range(num_p):
        for j in range(i + 1, num_p):
            if collide_detection(sim_particles[i], sim_particles[j]):
                particle_collision(sim_particles[i], sim_particles[j])

# 3. Eindposities en gemiddelde hoogte vergelijken
y_light = np.array([p.r[1] for p in sim_particles[:n_light]])
y_heavy = np.array([p.r[1] for p in sim_particles[n_light:]])

print(f"Gemiddelde y licht (m=1):  {y_light.mean():.2f}")
print(f"Gemiddelde y zwaar (m=20): {y_heavy.mean():.2f}")

fig, (ax_box, ax_hist) = plt.subplots(1, 2, figsize=(10, 6), gridspec_kw={'width_ratios': [1.2, 1]})

ax_box.scatter(
    [p.r[0] for p in sim_particles[:n_light]],
    y_light,
    c='blue', alpha=0.7, label='Licht (m=1)'
)
ax_box.scatter(
    [p.r[0] for p in sim_particles[n_light:]],
    y_heavy,
    c='red', alpha=0.7, label='Zwaar (m=20)'
)
ax_box.set_xlim(-box_half_x, box_half_x)
ax_box.set_ylim(-box_half_y, box_half_y)
ax_box.set_aspect('equal')
ax_box.set_xlabel('x')
ax_box.set_ylabel('y')
ax_box.set_title('Eindverdeling in de box')
ax_box.legend()

ax_hist.hist(y_light, bins=15, orientation='horizontal', alpha=0.6, color='blue', label='Licht')
ax_hist.hist(y_heavy, bins=15, orientation='horizontal', alpha=0.6, color='red', label='Zwaar')
ax_hist.axhline(y_light.mean(), color='blue', linestyle='--')
ax_hist.axhline(y_heavy.mean(), color='red', linestyle='--')
ax_hist.set_ylim(-box_half_y, box_half_y)
ax_hist.set_xlabel('Aantal deeltjes')
ax_hist.set_title('Hoogteprofiel')
ax_hist.legend()

plt.tight_layout()
plt.show()
```

```python

```
