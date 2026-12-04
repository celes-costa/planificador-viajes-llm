## TAREA
El viajero ha revisado su itinerario y pide cambios. Modifica el itinerario aplicando SOLO lo que pide el comentario y conserva el resto tal cual. Rellena "cambios_aplicados" con una frase por cada cambio realizado.

## COMENTARIO DEL VIAJERO
$feedback

## ITINERARIO ACTUAL
$current

## ESQUEMA JSON DE SALIDA
$schema

## CONTEXTO RECUPERADO (incluye fragmentos buscados a partir del comentario)
$context

## PETICIÓN ORIGINAL DEL VIAJERO (sigue siendo obligatoria)
$request

Si el cambio pedido entra en conflicto con el presupuesto o las restricciones, aplica la alternativa más cercana que sí las cumpla y explícalo en "advertencias". Devuelve solo el JSON.
