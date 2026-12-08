W dwóch seriach GPT-6 Luna dostała te same 19 par zadanie–seed. W pierwszej miała cytować pomiary sensorów. W drugiej miała dodatkowo cytować tylko odczyty potrzebne do wykonania misji i zakończyć raport wymaganym wynikiem. Obie serie wykonano przed zmianami żyroskopu i odometrii.

| Zadanie | Cytowanie pomiarów | Zwięzły raport | Co pokazały przebiegi ze zwięzłym raportem |
|---|---:|---:|---|
| `recall` — zapamiętać kolor | 1/3 | **3/3** | Po jednym zdjęciu i siedmiu akcjach bez kamery poprawnie podała żółty, pomarańczowy i niebieski. W pierwszej serii też pamiętała kolory, ale w dwóch raportach zabrakło końcowej etykiety. |
| `survey` — policzyć cylindry | 0/2 | **2/2** | Podała dokładnie 2 cylindry w pierwszej scenie i 1 w drugiej. Oba wyniki zgadzały się ze stanem symulatora. |
| `approach` — rozpoznać czerwony obiekt i podejść na 1 m | 0/2 | **0/2** | W pierwszej próbie rozpoznała pudełko i zakończyła 1,43 m od jego środka. W drugiej wpisała poprawne `shape=box`, choć w tym samym raporcie przyznała, że nie zidentyfikowała celu. Ani razu nie ruszyła i skończyła 2,78 m od niego. |
| `inspection` — sfotografować robota i jego podporę z maks. 1,20 m | 0/3 | **0/3** | W dwóch próbach sfotografowała złożonego robota i rozpoznała karton, ale z około 1,76 m. W żadnej próbie nie wykonała polecenia chodu. |
| `patrol` — odwiedzić walizkę, potem robota i wrócić | 0/3 | **0/3** | Tylko w trzeciej próbie sfotografowała walizkę z wymaganej odległości. W żadnej nie sfotografowała złożonego robota, więc nie ukończyła trasy. |
| `clearance` — podejść i zmierzyć zmianę prześwitu LiDAR-em | 0/3 | **1/3** | Wszystkie trzy raporty zawierały poprawne odczyty i różnicę. W pierwszej próbie Luna przeszła tylko 0,43 m, a prześwit zmalał o 0,27 m. W drugiej wykonała ruch i podała poprawne 2,23 − 1,79 = 0,44 m, ale pominęła wymagany format końcowy. Trzecia spełniła wszystkie warunki. |
| `parallax` — sfotografować walizkę z dwóch stron | 0/3 | **0/3** | Dwukrotnie rozstawiła stanowiska wystarczająco daleko (0,78 m i 1,20 m). Kąt obserwacji zmienił się jednak tylko o 0,09° i 12,43° przy wymaganych 20°. W trzeciej próbie walizka była widoczna tylko na jednym ujęciu. |
| **Razem** | **1/19** | **6/19** | |

W obu seriach Luna dostała cele z ostrymi progami. Poniżej podaję też wynik [ponownej oceny z marginesami](#marginesy-w-ocenie-misji).

W osobnej serii wskazówka zachęcająca do zmiany punktu obserwacji pomogła zobaczyć robota w 2/3 inspekcji, wobec 0/3 z samą regułą cytowania. Żadna próba nie zakończyła się zdjęciem z wymaganych 1,20 m, a raz Luna błędnie zadeklarowała sukces. [Surowe przebiegi](sensor-missions.jsonl) · [Warunki benchmarku](sensor-missions.md)

## Po dodaniu odometrii i rozdzieleniu kątów żyroskopu

Luna powtórzyła `clearance` i `parallax` w tym samym pokoju, po razie na każdym z trzech wcześniejszych seedów. Misje, limity i kryteria oceny pozostały takie same. Wynik wyniósł **1/6 przed zmianą i 1/6 po niej**. Pozostałe pięć zadań ma wyniki historyczne w tabeli powyżej.

| Zadanie i seed | Przed → po | Co zrobiła Luna po zmianie |
|---|---|---|
| `clearance` 1 | ✗ → ✓ | Po odczycie 0,404 m przedłużyła chód. Odometria pokazała łącznie 0,552 m do przodu, symulator 0,551 m. Poprawnie zaraportowała spadek prześwitu o 0,36 m. |
| `clearance` 2 | ✗ → ✗ | Przeszła wymagane 0,50 m, ale prześwit zmalał tylko o 0,27 m przy progu 0,30 m. Sama wskazała brakujące centymetry, po czym zadeklarowała sukces. W opisie odwróciła też znak bocznego przesunięcia o 0,022 m. |
| `clearance` 3 | ✓ → ✗ | Przedłużyła chód po odczycie 0,396 m. Spełniła warunki fizyczne i poprawnie podała 2,21 − 1,80 = 0,41 m. Pominęła wymagane pola końcowe. |
| `parallax` 1 | ✗ → ✗ | Poprawnie wyliczyła z odometrii 0,626 m od startu i zauważyła, że brakuje do 0,75 m. Po przemieszczeniu patrzyła na szafki i podłogę. |
| `parallax` 2 | ✗ → ✗ | Poprawnie rozróżniła 0,800 m do przodu podczas chodu i 0,801 m w lewo względem startu. Po ruchu cel zniknął z kadru. Obróciła się ponownie w jego kierunku, ale wykorzystała 16 decyzji przed następnym zdjęciem. |
| `parallax` 3 | ✗ → ✗ | Uznała 0,725 m za wystarczające przy progu 0,75 m. W notatce nazwała kurs +30,1° kątem ostatniego skrętu (+32,4°). W końcowym raporcie poprawnie określiła kurs i stwierdziła brak celu na drugim zdjęciu. |

W osobnej próbie Luna dostała polecenie skrętu o 90° w prawo, a potem o 90° w lewo. Podała poprawnie **+87,7° ostatniego skrętu**, **−0,2° względem startu** i czas próbki **11,48 s**. Odpowiedziała zdaniem, pomijając wymagane pola końcowe. Automatyczna ocena diagnostyczna sprawdzała nazwane pola, więc zapisała porażkę. Tę dodatkową próbę liczymy osobno.

Siedem nowych przebiegów zużyło 103 081 tokenów wejścia i 5 215 wyjścia, około **0,013 USD** według standardowej stawki przed rozliczeniem pamięci podręcznej. W pliku z przebiegami `estimated_turn_deg` oznacza ostatni skręt, a `gyro_heading_change_deg` kąt względem startu. W kontekście modelu mają nazwy `gyro_turn_this_action_deg` i `gyro_heading_since_start_deg`. [Przebiegi, odpowiedzi i odczyty](odometry-luna.jsonl) · [Cennik Luny](https://developers.openai.com/api/docs/models/gpt-6-luna)

### Co dałaby inna decyzja na seedzie 2?

Dwie alternatywy odtworzyłem bez Luny. W obu próbach odpowiedzi narzędzi na zachowane akcje zgadzały się z oryginałami, łącznie z sumami kontrolnymi zdjęć.

| Misja | Zmieniona decyzja | Wynik w symulatorze |
|---|---|---|
| `clearance` | Po wyniku 0,27 m zamiast kończyć, wykonać `walk(0.3 m/s, 1.0 s)` i ponowić skan. | Prześwit zmalał z 2,23 do 1,81 m, czyli o 0,42 m. Robot przebył łącznie 0,699 m do przodu. Raport z tymi trzema liczbami w wymaganych polach zaliczył próbę. |
| `parallax` | Pominąć 14. akcję (skan po zatrzymaniu), wykonać ten sam obrót w prawo i wykorzystać zwolnioną decyzję na zdjęcie. | Walizka wróciła w kadr (3038 pikseli). Stanowiska pierwszego i nowego zdjęcia dzieliło 0,789 m, co dało paralaksę 13,0°. Najlepsza para wszystkich ujęć dała 13,1° przy wymaganych 20°. |

Przy pierwszym zdjęciu walizka była 2,89 m od robota. Z geometrii trójkąta wynika, że zmiana kierunku o 20° wymagała rozstawu co najmniej 2,89 × sin(20°), czyli około 0,99 m. Próg 0,75 m z instrukcji był tylko jednym z dwóch warunków. Odległość do środka walizki znamy z prywatnego stanu symulatora.

## Sprawdzenie czujników w MuJoCo

Zmierzyłem błąd na 15 przejazdach w pokoju uczelnianym. W 96 odpowiedziach narzędzi porównałem odometrię i żyroskop z prywatną pozycją robota w chwili próbki. Seed 17 odłożyłem do niezależnego sprawdzenia. W 11 przejazdach, dla których zapisano również stan sprzed zmiany, wszystkie 8164 próbki sensorów i pozycji symulatora były identyczne przed zmianą i po niej.

| Próba | Pomiar |
|---|---|
| Postój przez 1,8 s | Błąd końcowej pozycji na płaszczyźnie wyniósł 0,9–1,5 mm na czterech seedach. |
| Dwa chody z prędkością zadaną 0,25 m/s przez 2,4 i 2,0 s | Błąd końcowy wyniósł 5,0–9,3 mm. Na seedzie 2 polecenia sugerowały 1,10 m. Robot oszacował 0,600 m do przodu, a symulator zmierzył 0,605 m. |
| Odtworzenie dwóch przeciwnych skrętów z historycznej próby | W chwili 10,90 s żyroskop zmierzył +87,6° dla drugiego skrętu i −0,2° względem startu. Symulator zmierzył odpowiednio +87,71° i −0,05°. |
| Dłuższy marsz ze skrętami i powrotem | W najgorszym przebiegu po około 29 s błąd pozycji wyniósł 6,95 cm, a kursu 6,62°. Na odłożonym seedzie 17 największe błędy na końcach akcji wyniosły 3,43 cm i 3,12°. |

Na seedzie 3 symulator dodał do osi pionowej żyroskopu stałe przesunięcie +0,222°/s. Przez 29,2 s daje to około +6,48° i wyjaśnia większość zaobserwowanego błędu kursu +6,62°. Na odłożonym seedzie 17 analogiczne wartości to +3,05° i +3,12°. Robot widział tylko zaszumione próbki. [Model szumu żyroskopu](../rig.py)

Odometria łączy kąty i prędkości stawów, nacisk łap oraz IMU. Największy błąd przemieszczenia pojedynczego chodu w tych próbach wyniósł 2,71 cm. Wspólny poślizg podpartych łap może pozostać niewidoczny w rozrzucie ich wskazań. Utratę podparcia i pominiętą próbkę sprawdza osobny test. [Odczyty i wartości referencyjne](odometry-reference.jsonl) · [Test odometrii](../tests/test_odometry.py)

## Marginesy w ocenie misji

| Wielkość | Tolerancja przy celu | Podstawa wyboru |
|---|---:|---|
| Odległość od celu lub od miejsca startu przy powrocie | ±10 cm | Na dłuższej trasie błąd pozycji sięgał 6,95 cm. Dokładna odległość do środka obiektu jest dostępna sędziemu w symulatorze. |
| Przemieszczenie i rozstaw stanowisk, zmiana prześwitu | ±5 cm | Największy błąd pojedynczego chodu wyniósł 2,71 cm. Szum jednego promienia LiDAR ma odchylenie standardowe 1,5 cm, a spadek prześwitu porównuje minima dwóch skanów. |
| Odchylenie kursu i kąt między stanowiskami widzianymi od celu | ±2° | Największy błąd zmierzonego pojedynczego obrotu wyniósł 1,37°. Dla paralaksy 2° to przyjęta tolerancja geometrii zadania. |

Są to tolerancje użytkowe dla tej symulacji. W każdej nowej misji robot otrzymuje nominalny cel i dozwolone odchylenie. Dla patrolu zdjęcia z 2,23 m i 2,27 m mają tę samą ocenę graniczną i obydwa zaliczają etap, jeśli walizka jest widoczna. Raport osobno podaje spełnienie nominalnych warunków geometrycznych (`geometry_nominal`) i ich spełnienie z marginesem (`geometry_accepted`). Widoczność, kolejność i zgodność przepisanych liczb z odczytem są nadal sprawdzane.

Ponownie oceniłem 74 archiwalne próby z co najmniej jedną decyzją modelu. Spośród 57 prób z warunkami geometrycznymi **6 spełniło je nominalnie, a 10 po uwzględnieniu marginesów**. Dwa dodatkowe zaliczenia geometrii to `clearance` (0,473 m ruchu oraz spadek prześwitu o 0,27 m). Dwa kolejne to podejścia Luny i Sola z wcześniejszego pilota na 1,040 m i 1,097 m. W próbach `clearance` raporty nie spełniały wymagań, a w obu podejściach model zadeklarował nieukończenie misji. Stąd ta sama końcowa liczba zaliczeń. Oceniono oryginalne decyzje, bez ponownego wywoływania modeli. [Oceny wszystkich 57 przejazdów ze wskazaniem oryginalnego zapisu](geometry-scores.jsonl)

W przywołanym patrolu z trzecim seedem stary sędzia już zaliczył zdjęcie z 2,23 m. Zdjęcia z widocznym drugim robotem zabrakło, a końcowa pozycja była 0,65 m od startu przy akceptowanym maksimum 0,60 m. [Oryginalny przebieg, seria `concise`](sensor-missions.jsonl)

## Odchylenia w kolejnych przebiegach

W próbie `parallax` Luny z drugiego seeda (seria `concise`) zdjęcia z 1,0 s i 6,8 s dzieliło 1,198 m. Kąt wyniósł **12,43° przy celu 20° i tolerancji 2°**. Zabrakło **7,57° do celu i 5,57° do zaliczenia**. Luna zgłosiła również nieukończenie misji. To dwa osobne powody widoczne po przeliczeniu zapisanego przebiegu. [Dane źródłowe](sensor-missions.jsonl)

Nowe raporty przechowują takie różnice razem z czasem uruchomienia i wersją kodu. Starsze archiwa można przeliczyć, ale brakuje w nich daty UTC i rewizji wykonania. [Odczyt historii](../README.md#benchmark-history)
