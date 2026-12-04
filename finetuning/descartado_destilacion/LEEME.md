# Destilación con Gemini (probada y descartada)

`destilar_dataset.py` construía el dataset usando Gemini como profesor: generaba itinerarios con el mismo contexto RAG que el modelo pequeño y solo guardaba los que superaban los filtros de la app y una nota del juez de al menos 4,5/5.

Se probó el 3 de diciembre de 2026 (9 intentos, 5 aceptados) y se descartó por dos motivos:

1. **Cuota gratuita**: el juez y el profesor comparten una cuota diaria muy baja (unos 5 ejemplos válidos el primer día), insuficiente para llegar a 120 ejemplos antes de la entrega sin pagar.
2. **Términos de uso**: las condiciones de la API de Gemini prohíben usar el servicio para desarrollar modelos que compitan con él. Un modelo académico de itinerarios no parece un competidor, pero la cláusula es amplia y se prefirió no depender de esa interpretación.

El dataset final se compone por reglas a partir de la base de conocimiento real (Wikivoyage) con `finetuning/build_dataset.py`. El script se conserva como referencia y no forma parte del flujo de la aplicación.
