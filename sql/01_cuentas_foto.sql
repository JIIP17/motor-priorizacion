-- Foto de cuentas de una campaña: una fila por obligación con montos, segmento y fecha de compra.
-- Montos con MAX(): una obligación puede repetirse en la tabla de cartera (una fila por cesión) y
-- sumarla inflaría el monto x2, x3 o x4. Se agrupa por obligación y se suma por cliente en pandas.
SELECT
    o.id_obligacion,
    o.id_deudor,
    d.documento_hash               AS id_cuenta,      -- identificador seudonimizado, nunca el documento
    d.sueldo,
    o.id_campana,
    o.monto_campania,
    o.moneda,
    IFNULL(o.dias_mora, 0)         AS dias_mora,
    MAX(o.capital)                 AS capital,
    MAX(o.deuda_total)             AS deuda_total,
    o.id_segmento,
    o.producto,
    o.fecha_vencimiento,
    CASE o.tipo_inicio_gestion
        WHEN 0 THEN 'Ilocalizado'
        WHEN 1 THEN 'Seguimiento'
        WHEN 2 THEN 'Prob. Pago'
        WHEN 3 THEN 'Convenio'
        ELSE '-'
    END                            AS tipo_inicio,
    MAX(oc.fecha_compra)           AS fecha_compra
FROM obligacion o
INNER JOIN deudor d             ON d.id_deudor = o.id_deudor
LEFT  JOIN obligacion_cartera oc ON oc.nro_operacion = o.nro_operacion
WHERE o.eliminado  = 0
  AND o.activo     = 1
  AND o.id_campana = :id_campana
GROUP BY
    o.id_obligacion, o.id_deudor, d.documento_hash, d.sueldo, o.id_campana, o.monto_campania,
    o.moneda, o.dias_mora, o.id_segmento, o.producto, o.fecha_vencimiento, o.tipo_inicio_gestion;
