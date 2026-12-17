-- Teléfonos activos de las cuentas de una campaña con su MEJOR resultado histórico.
-- El escalón de alcanzabilidad sale de la agrupación nativa de contactabilidad del CRM
-- (Contacto Directo / Indirecto / Por Determinar / Sin Contacto / Sin Gestión), así los códigos
-- nuevos entran solos sin mantener listas a mano.
SELECT DISTINCT
    o.id_obligacion,
    d.documento_hash        AS id_cuenta,
    t.id_telefono,
    t.numero,
    t.contacto,
    t.tipo_busqueda,
    t.plan_linea,
    c.descripcion           AS estado_contacto,
    r.codigo                AS codigo_gestion,
    t.nro_registros         AS n_registros
FROM telefono t
INNER JOIN obligacion o
        ON o.id_deudor  = t.id_deudor
       AND o.id_campana = :id_campana
INNER JOIN deudor d             ON d.id_deudor           = t.id_deudor
LEFT  JOIN gestion g            ON g.id_gestion          = t.id_mejor_gestion
LEFT  JOIN resultado r          ON r.id_resultado        = g.id_resultado
LEFT  JOIN contactabilidad c    ON c.id_contactabilidad  = r.id_contactabilidad
WHERE t.eliminado = 0
  AND t.activo    = 1
  AND o.activo    = 1
  AND o.eliminado = 0
ORDER BY t.id_telefono;      -- orden estable: el ranking desempata por orden de carga
