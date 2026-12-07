"""Approximation of the Ballsdex v3 models the aichat tools touch (fields and managers only)."""
from django.db import models
from django.db.models import ExpressionWrapper, F, IntegerField


class EnabledManager(models.Manager):
    def get_queryset(self):
        return super().get_queryset().filter(enabled=True)


class Ball(models.Model):
    country = models.CharField(max_length=48)
    short_name = models.CharField(max_length=12, null=True, blank=True)
    rarity = models.FloatField(default=1)
    attack = models.IntegerField(default=100)
    health = models.IntegerField(default=100)
    enabled = models.BooleanField(default=True)
    tradeable = models.BooleanField(default=True)
    capacity_name = models.CharField(max_length=64, default="cap")
    capacity_description = models.CharField(max_length=256, default="desc")
    credits = models.CharField(max_length=64, default="")
    collection_card = models.FileField(null=True, blank=True)
    objects = models.Manager()
    enabled_objects = EnabledManager()

    class Meta:
        app_label = "bd_models"


class HiddenManager(models.Manager):
    def get_queryset(self):
        return super().get_queryset().filter(hidden=False)


class Special(models.Model):
    name = models.CharField(max_length=64)
    emoji = models.CharField(max_length=64, default="")
    catch_phrase = models.CharField(max_length=128, default="")
    tradeable = models.BooleanField(default=True)
    hidden = models.BooleanField(default=False)
    start_date = models.DateTimeField(null=True)
    end_date = models.DateTimeField(null=True)
    objects = models.Manager()
    enabled_objects = HiddenManager()

    class Meta:
        app_label = "bd_models"


class Player(models.Model):
    discord_id = models.BigIntegerField(unique=True)
    money = models.IntegerField(default=0)

    class Meta:
        app_label = "bd_models"


class InstanceQS(models.QuerySet):
    def with_stats(self):
        return self.annotate(
            attack=ExpressionWrapper(F("ball__attack") * (100 + F("attack_bonus")) / 100, output_field=IntegerField()),
            health=ExpressionWrapper(F("ball__health") * (100 + F("health_bonus")) / 100, output_field=IntegerField()),
        )


class BallInstance(models.Model):
    ball = models.ForeignKey(Ball, on_delete=models.CASCADE)
    player = models.ForeignKey(Player, on_delete=models.CASCADE)
    special = models.ForeignKey(Special, null=True, on_delete=models.SET_NULL)
    favorite = models.BooleanField(default=False)
    tradeable = models.BooleanField(default=True)
    catch_date = models.DateTimeField(auto_now_add=True)
    attack_bonus = models.IntegerField(default=0)
    health_bonus = models.IntegerField(default=0)
    objects = InstanceQS.as_manager()

    class Meta:
        app_label = "bd_models"
