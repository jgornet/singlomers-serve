{{- define "sw.name" -}}{{ .Release.Name }}{{- end -}}
{{- define "sw.labels" -}}
app.kubernetes.io/name: singlomers-web
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end -}}
{{- define "sw.selector" -}}
app.kubernetes.io/name: singlomers-web
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
{{- define "sw.image" -}}{{ .Values.image.repository }}:{{ .Values.image.tag }}{{- end -}}
{{- define "sw.mcpImage" -}}{{ default (printf "%s-mcp" .Values.image.repository) .Values.mcp.image.repository }}:{{ default .Values.image.tag .Values.mcp.image.tag }}{{- end -}}
{{- define "sw.serviceAccountName" -}}{{ default "default" (and .Values.serviceAccount .Values.serviceAccount.name) }}{{- end -}}
{{- define "sw.host" -}}{{ if .Values.gateway.enabled }}{{ required "gateway.host" .Values.gateway.host }}{{ else }}{{ .Values.ingress.host }}{{ end }}{{- end -}}
{{- define "sw.publicURL" -}}{{ if .Values.auth.publicURL }}{{ .Values.auth.publicURL }}{{ else }}https://{{ include "sw.host" . }}{{ end }}{{- end -}}
