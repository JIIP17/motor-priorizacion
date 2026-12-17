-- Resumen de gestiones por cliente (últimos 3 meses): mejor código, último código y número de gestiones.
-- :fecha_corte deja fuera lo registrado después de la noche que se calcula, para que una corrida
-- repetida al día siguiente dé el mismo resultado. Se corta por fecha_registro (con hora), porque
-- fecha_gestion se guarda sin hora.
SELECT
    d.documento_hash                         AS id_cuenta,
    MIN(r.codigo)                            AS mejor_codigo,
    SUBSTRING_INDEX(GROUP_CONCAT(r.codigo ORDER BY g.fecha_gestion DESC), ',', 1) AS ultimo_codigo,
    MAX(g.fecha_gestion)                     AS fecha_ultima_gestion,
    COUNT(g.id_gestion)                      AS nro_gestiones
FROM gestion g
INNER JOIN deudor d    ON d.id_deudor    = g.id_deudor
INNER JOIN resultado r ON r.id_resultado = g.id_resultado
WHERE g.eliminado      = 0
  AND g.id_campana     = :id_campana
  AND g.id_tipo_gestion IN (1, 3, 10, 13, 14, 15)          -- llamada, campo, IVR, mensajería...
  AND g.fecha_gestion  >= DATE_FORMAT(:fecha_corte - INTERVAL 3 MONTH, '%Y-%m-01')
  AND g.fecha_registro <= CONCAT(:fecha_corte, ' 23:59:59')
GROUP BY d.documento_hash;
