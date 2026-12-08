W dwóch seriach GPT-6 Luna dostała te same 19 par zadanie–seed. W pierwszej miała cytować pomiary sensorów. W drugiej miała dodatkowo cytować tylko odczyty potrzebne do wykonania misji i zakończyć raport wymaganym wynikiem.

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

W osobnej serii wskazówka zachęcająca do zmiany punktu obserwacji pomogła zobaczyć robota w 2/3 inspekcji, wobec 0/3 z samą regułą cytowania. Żadna próba nie zakończyła się zdjęciem z wymaganych 1,20 m, a raz Luna błędnie zadeklarowała sukces. [Surowe przebiegi](sensor-missions.jsonl) · [Warunki benchmarku](sensor-missions.md)
