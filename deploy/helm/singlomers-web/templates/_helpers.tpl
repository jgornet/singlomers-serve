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
{{- define "sw.serviceAccountName" -}}{{ default "default" (and .Values.serviceAccount .Values.serviceAccount.name) }}{{- end -}}
