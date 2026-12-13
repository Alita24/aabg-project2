### `classifier.py`
notebooklm:
- get me anything you can from these slides about generating sketches

claude:
- what mmh3 hash functions are there - list 10
- Jakie są inne metody oprócz Jaccarda i containment, które mogą dać lepsze wyniki?
- Jak mozna obliczać wagi hashy potrzebne w tych nowych metodach klasyfikacji? (stąd  szkic `build_model` i `calculate_hash_weights`)


### `experiments.py`
- Czy moge jakos zapisać te sketche, żeby ich nie obliczać za każdym razem podczas walidacji krzyżowej i downsamplingu?
- Jak wykorzystać te chunks (fragmenty sketchy) w tej walidacji i wykresach? Pomóż to zaimplementować