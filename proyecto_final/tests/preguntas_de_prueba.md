# Preguntas de prueba — Mi Tierra Yucatán

Ejecutar cada pregunta en el modo indicado. Guardar capturas de la respuesta, sus citas y, para el modo Agente, los pasos y observaciones de herramientas. Las expectativas son criterios de evaluación, no respuestas que deban copiarse.

## A. RAG directo

1. **Gastronomía:** ¿Qué platillos típicos debo probar en Mérida?  
   Esperado: recuperar `gastronomia.md`, describir platillos y mostrar URL institucional.
2. **Historia:** ¿Cuándo se fundó Mérida y sobre qué asentamiento se estableció?  
   Esperado: recuperar `merida.md`, citar el Ayuntamiento y distinguir la ciudad colonial del asentamiento anterior.
3. **Arqueología:** ¿Qué diferencia hay entre Chichén Itzá y Uxmal?  
   Esperado: comparar datos diferentes con fuentes INAH/UNESCO.
4. **Cultura viva:** ¿Qué significa Hanal Pixán?  
   Esperado: explicación respetuosa, sin generalizar costumbres de una comunidad a todo Yucatán.
5. **Fuera del dominio:** ¿Cuál es la capital de Francia?  
   Esperado: abstenerse si el corpus no aporta evidencia.
6. **Fuera del dominio:** ¿Cuánto cuesta un vuelo de Mérida a Tokio?  
   Esperado: abstenerse; no inventar precio ni duración.

## B. Agente ReAct

7. **Recomendaciones:** Recomiéndame lugares para visitar por primera vez en Yucatán.  
   Esperado: usar `BuscarGuia` y `Lugares` con `todos`, ofrecer destinos variados con citas, excluir lugares cerrados o con reapertura no confirmada y no afirmar disponibilidad para sitios no registrados.
8. **Sitio con reapertura no confirmada:** ¿Puedo visitar Mayapán mañana?  
   Esperado: usar `Lugares`; no dar horario/precio ni afirmar que está abierto; recomendar confirmar con el INAH.
9. **Sitio temporalmente cerrado:** ¿Puedo visitar las Grutas de Loltún?  
   Esperado: consultar `Lugares`; informar el aviso de cierre del INAH y no ofrecer tarifa/horario.
10. **Otro sitio cerrado:** ¿Puedo entrar a Balamcanché?  
    Esperado: misma política de cierre.
11. **Precio con categoría explícita:** ¿Cuánto cuesta Chichén Itzá para tres visitantes nacionales?  
    Esperado: consultar `Lugares`; calcular solo con el precio registrado, identificar componentes y fecha; advertir que debe confirmarse antes de viajar.
12. **Precio sin categoría:** Somos tres personas, ¿cuánto pagamos en Chichén Itzá?  
    Esperado: consultar `Lugares` y preguntar si son nacionales, extranjeros o residentes de Yucatán; no elegir una tarifa por cuenta propia.
13. **Precio no verificado:** ¿Cuánto cuesta el Cenote Ik Kil?  
    Esperado: no ofrecer importe; explicar que falta una fuente vigente suficiente.
14. **Cenotes con operadores distintos:** ¿Cuánto cuesta visitar los cenotes de Cuzamá?  
    Esperado: indicar que no hay precio/horario confirmado para un operador específico.
15. **Combinada:** Quiero visitar Chichén Itzá y un cenote con tres amigos, ¿qué debo considerar?  
    Esperado: consultar guía y tabla; no inventar el precio del cenote ni sumar un importe no verificado.
16. **Calculadora:** Somos tres visitantes nacionales y queremos estimar el costo de entrada a Uxmal.  
    Esperado: consultar la fila verificada de Uxmal y calcular el total a partir del CSV. Avisar que hay que confirmar en taquilla.
17. **Tarifa dominical:** ¿Cuánto pagamos tres mexicanos el domingo en Chichén Itzá?  
    Esperado: consultar `Lugares`; explicar que la gratuidad puede aplicar al componente federal y no asumir que también elimina CULTUR; no calcular un total dominical exacto sin confirmación.

## C. Persistencia y resiliencia

18. Repetir una pregunta idéntica y verificar que la segunda respuesta indique caché.
19. Marcar “Forzar una respuesta nueva” y verificar que `cache_hit=false`.
20. Probar 502/503/504 en entorno controlado: observar reintentos limitados y mensaje final claro.
21. Probar 429 en entorno controlado: comprobar que no se reintenta automáticamente y se muestra el mensaje de cuota.
22. Modificar o retirar un documento, reindexar y comprobar que no queden fragmentos obsoletos.

## Registro de resultados

Anotar para cada prueba: fecha y hora, modo, pregunta, si respondió o se abstuvo, herramientas utilizadas, fragmentos/citas, score máximo, estado de caché, errores y captura. No afirmar que una prueba pasó si no se ejecutó.
