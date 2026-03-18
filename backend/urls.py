from django.contrib import admin
from django.urls import path
from .views import get_gold_data

urlpatterns = [
    path('admin/', admin.site.urls),
    path('api/gold-data/', get_gold_data, name='get_gold_data'),
]
